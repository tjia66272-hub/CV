/* All pixel data stays inside this worker and its parent page (100% client-side OpenCV.js 4.10.0). */
const CDN_LAB = 'https://cdn.jsdelivr.net/gh/muliuqing999/face-light-lab@main/docs/';
const CDN_OCV = 'https://cdn.jsdelivr.net/gh/opencv/opencv@4.x/samples/dnn/face_detector/';
const CDN_SSD = 'https://cdn.jsdelivr.net/gh/opencv/opencv_3rdparty@dnn_samples_face_detector_20170830/';

importScripts(CDN_LAB + 'opencv.js');

const FILES = {
  yunet: 'face_detection_yunet_2023mar.onnx',
  haar: 'haarcascade_frontalface_default.xml',
  zerodce: 'zero_dce_wider.onnx',
  rescorer: 'face_rescorer_cnn.onnx',
  router: 'illum_router.json',
  fusion: 'iaf_fusion.json',
  ssdProto: 'deploy.prototxt',
  ssdModel: 'res10_300x300_ssd_iter_140000.caffemodel',
};

const ILLUM_LABELS_ZH = {
  normal: '正常光照',
  low_light: '低照度',
  backlight: '逆光',
  glare: '局部强光/过曝',
  uneven: '光照不均',
};

let cvMod = null;
let yn = null;
let haar = null;
let clahe = null;
let zeroDceNet = null;
let rescorerNet = null;
let ssdNet = null;
let ssdLoading = null;
let routerCfg = null;
let fusionCfg = { beta_boost: 0.75, enh_only_discount: 0.85, alpha_cnn: 0.20, cnn_min_size: 20.0 };

async function fetchToFS(c, name, fallbackUrl, preferFallback = false) {
  let r = preferFallback && fallbackUrl ? await fetch(fallbackUrl).catch(() => null) : await fetch(name).catch(() => null);
  if (!r || !r.ok) {
    r = await fetch(preferFallback ? name : (fallbackUrl || name));
  }
  if (!r || !r.ok) throw new Error('模型下载失败：' + name);
  const bytes = new Uint8Array(await r.arrayBuffer());
  try { c.FS_unlink('/' + name); } catch (_) {}
  c.FS_createDataFile('/', name, bytes, true, false, false);
}

async function ensureSSD(c) {
  if (ssdNet) return ssdNet;
  if (!ssdLoading) {
    self.postMessage({ status: '正在首次按需加载 ResNet10-SSD 模型（约 10.7 MB）…' });
    ssdLoading = (async () => {
      await Promise.all([
        fetchToFS(c, FILES.ssdProto, CDN_OCV + FILES.ssdProto),
        fetchToFS(c, FILES.ssdModel, CDN_SSD + FILES.ssdModel, true),
      ]);
      ssdNet = c.readNetFromCaffe(FILES.ssdProto, FILES.ssdModel);
      return ssdNet;
    })();
  }
  return ssdLoading;
}

async function fetchOptionalToFS(c, name) {
  try {
    const r = await fetch(name);
    if (!r.ok) return false;
    const bytes = new Uint8Array(await r.arrayBuffer());
    if (bytes.length < 16) return false;
    try { c.FS_unlink('/' + name); } catch (_) {}
    c.FS_createDataFile('/', name, bytes, true, false, false);
    return true;
  } catch (_) {
    return false;
  }
}

async function init(c) {
  cvMod = c;
  const [, , hasDce, hasRescorer, routerJson, fusionJson] = await Promise.all([
    fetchToFS(c, FILES.yunet, CDN_LAB + FILES.yunet),
    fetchToFS(c, FILES.haar, CDN_LAB + FILES.haar),
    fetchOptionalToFS(c, FILES.zerodce),
    fetchOptionalToFS(c, FILES.rescorer),
    fetch(FILES.router).then(r => r.ok ? r.json() : null).catch(() => null),
    fetch(FILES.fusion).then(r => r.ok ? r.json() : null).catch(() => null),
  ]);
  if (routerJson && routerJson.layers) routerCfg = routerJson;
  if (fusionJson) fusionCfg = Object.assign(fusionCfg, fusionJson);

  yn = new c.FaceDetectorYN(FILES.yunet, '', new c.Size(320, 320), 0.7, 0.3, 5000);
  haar = new c.CascadeClassifier();
  if (!haar.load(FILES.haar)) throw new Error('Haar 级联加载失败');
  clahe = new c.CLAHE(2.0, new c.Size(8, 8));
  if (hasDce) zeroDceNet = c.readNetFromONNX(FILES.zerodce);
  if (hasRescorer) rescorerNet = c.readNetFromONNX(FILES.rescorer);

  self.onmessage = async ({ data }) => {
    try {
      await run(c, data);
    } catch (e) {
      console.error(e);
      self.postMessage({ error: '检测失败：' + (e && e.message ? e.message : '请换一张较小的照片重试。') });
    }
  };
  self.postMessage({ ready: true, hasCustomWeights: Boolean(zeroDceNet && rescorerNet && routerCfg) });
}

self.cv.then(c => {
  init(c).catch(e => {
    console.error(e);
    self.postMessage({ fatal: true, error: e && e.message ? e.message : '初始化失败' });
  });
});

function percentileSorted(sorted, p) {
  const n = sorted.length;
  if (n === 0) return 0;
  const idx = (p / 100.0) * (n - 1);
  const lo = Math.floor(idx);
  const hi = Math.min(n - 1, Math.ceil(idx));
  return sorted[lo] + (idx - lo) * (sorted[hi] - sorted[lo]);
}

function predictIllumination(c, bgr) {
  const mem = [];
  const take = v => { mem.push(v); return v; };
  const mat = () => take(new c.Mat());
  try {
    const h = bgr.rows, w = bgr.cols;
    const scale = Math.min(1.0, 256.0 / Math.max(h, w));
    let small = bgr;
    if (scale < 1.0) {
      small = mat();
      c.resize(bgr, small, new c.Size(Math.max(16, Math.round(w * scale)), Math.max(16, Math.round(h * scale))), 0, 0, c.INTER_AREA);
    }
    const lab = mat(), hsv = mat();
    c.cvtColor(small, lab, c.COLOR_BGR2Lab);
    c.cvtColor(small, hsv, c.COLOR_BGR2HSV);
    const sh = small.rows, sw = small.cols, N = sh * sw;
    const labD = lab.data, hsvD = hsv.data, bgrD = small.data;

    const L = new Float32Array(N);
    let sumL = 0, sumS = 0, darkCnt = 0, vDarkCnt = 0, brightCnt = 0, satClipCnt = 0;
    for (let i = 0, j = 0; i < N; i++, j += 3) {
      const lv = labD[j] / 255.0;
      const sv = hsvD[j + 1] / 255.0;
      const vv = hsvD[j + 2] / 255.0;
      L[i] = lv;
      sumL += lv;
      sumS += sv;
      if (lv < 0.20) darkCnt++;
      if (lv < 0.12) vDarkCnt++;
      if (vv > 0.94) brightCnt++;
      if (bgrD[j] >= 250 || bgrD[j + 1] >= 250 || bgrD[j + 2] >= 250) satClipCnt++;
    }
    const meanL = sumL / N;
    let varL = 0;
    for (let i = 0; i < N; i++) { const d = L[i] - meanL; varL += d * d; }
    const stdL = Math.sqrt(varL / N);

    const sortedL = Float32Array.from(L).sort();
    const p05 = percentileSorted(sortedL, 5);
    const p25 = percentileSorted(sortedL, 25);
    const p50 = percentileSorted(sortedL, 50);
    const p75 = percentileSorted(sortedL, 75);
    const p95 = percentileSorted(sortedL, 95);

    const y0 = Math.floor(sh / 4), y1 = Math.max(y0 + 1, Math.floor((3 * sh) / 4));
    const x0 = Math.floor(sw / 4), x1 = Math.max(x0 + 1, Math.floor((3 * sw) / 4));
    let cSum = 0, cCnt = 0, bSum = 0, bCnt = 0;
    let leftSum = 0, leftCnt = 0, rightSum = 0, rightCnt = 0;
    const mid = Math.floor(sw / 2);
    for (let y = 0; y < sh; y++) {
      const rowOff = y * sw;
      for (let x = 0; x < sw; x++) {
        const v = L[rowOff + x];
        if (y >= y0 && y < y1 && x >= x0 && x < x1) { cSum += v; cCnt++; }
        else { bSum += v; bCnt++; }
        if (x < mid) { leftSum += v; leftCnt++; }
        else { rightSum += v; rightCnt++; }
      }
    }
    const centerMean = cCnt > 0 ? cSum / cCnt : meanL;
    const borderMean = bCnt > 0 ? bSum / bCnt : centerMean;
    const centerVsBorder = centerMean - borderMean;
    const horizAsym = Math.abs((leftCnt ? leftSum / leftCnt : 0) - (rightCnt ? rightSum / rightCnt : 0));

    const gridMeans = [];
    for (let r = 0; r < 4; r++) {
      const ry0 = Math.floor((r * sh) / 4);
      const ry1 = Math.max(ry0 + 1, Math.floor(((r + 1) * sh) / 4));
      for (let col = 0; col < 4; col++) {
        const cx0 = Math.floor((col * sw) / 4);
        const cx1 = Math.max(cx0 + 1, Math.floor(((col + 1) * sw) / 4));
        let gs = 0, gc = 0;
        for (let y = ry0; y < ry1; y++) {
          const ro = y * sw;
          for (let x = cx0; x < cx1; x++) { gs += L[ro + x]; gc++; }
        }
        gridMeans.push(gc ? gs / gc : 0);
      }
    }
    const gmMean = gridMeans.reduce((a, b) => a + b, 0) / gridMeans.length;
    const blockStd = Math.sqrt(gridMeans.reduce((a, b) => a + (b - gmMean) * (b - gmMean), 0) / gridMeans.length);

    const feats = [
      meanL, stdL, p05, p25, p50, p75, p95,
      darkCnt / N, vDarkCnt / N, brightCnt / N, satClipCnt / N,
      p95 - p05, centerVsBorder, horizAsym, blockStd, sumS / N,
    ];

    let x = feats.map((v, i) => (v - routerCfg.feat_mean[i]) / Math.max(routerCfg.feat_std[i], 1e-6));
    for (let li = 0; li < routerCfg.layers.length; li++) {
      const { W, b } = routerCfg.layers[li];
      const out = new Array(W.length);
      const relu = li < routerCfg.layers.length - 1;
      for (let o = 0; o < W.length; o++) {
        let s = b[o];
        const row = W[o];
        for (let k = 0; k < x.length; k++) s += row[k] * x[k];
        out[o] = relu ? Math.max(0.0, s) : s;
      }
      x = out;
    }
    const maxLogit = Math.max(...x);
    const exps = x.map(v => Math.exp(v - maxLogit));
    const sumExp = exps.reduce((a, b) => a + b, 0);
    const probsArr = exps.map(v => v / sumExp);
    let topIdx = 0;
    for (let i = 1; i < probsArr.length; i++) if (probsArr[i] > probsArr[topIdx]) topIdx = i;
    const label = routerCfg.classes[topIdx];
    const probs = {};
    routerCfg.classes.forEach((cls, i) => { probs[cls] = probsArr[i]; });
    return { label, label_zh: ILLUM_LABELS_ZH[label] || label, probs };
  } finally {
    for (const item of mem.reverse()) item.delete();
  }
}

function applyClahe(c, bgr, dst) {
  const lab = new c.Mat(), channels = new c.MatVector(), out = new c.Mat();
  let L = null;
  try {
    c.cvtColor(bgr, lab, c.COLOR_BGR2Lab);
    c.split(lab, channels);
    L = channels.get(0);
    clahe.apply(L, out);
    channels.set(0, out);
    c.merge(channels, lab);
    c.cvtColor(lab, dst, c.COLOR_Lab2BGR);
  } finally {
    if (L) L.delete();
    out.delete();
    channels.delete();
    lab.delete();
  }
}

function applyRetinex(c, bgr, dst) {
  const lab = new c.Mat(), channels = new c.MatVector(), out = new c.Mat(), f = new c.Mat(), blur = new c.Mat();
  let L = null;
  try {
    c.cvtColor(bgr, lab, c.COLOR_BGR2Lab);
    c.split(lab, channels);
    L = channels.get(0);
    L.convertTo(f, c.CV_32F);
    c.GaussianBlur(f, blur, new c.Size(0, 0), 24, 24, c.BORDER_DEFAULT);
    const l = f.data32F, b = blur.data32F;
    const v = new Float32Array(l.length);
    for (let i = 0; i < l.length; i++) v[i] = Math.log1p(l[i]) - Math.log1p(b[i]);
    const s = Float32Array.from(v).sort();
    const lo = percentileSorted(s, 1), hi = percentileSorted(s, 99);
    L.copyTo(out);
    const dest = out.data;
    if (hi - lo > 1e-6) {
      const inv = 255.0 / (hi - lo);
      for (let i = 0; i < v.length; i++) dest[i] = Math.min(255, Math.max(0, Math.round((v[i] - lo) * inv)));
    }
    channels.set(0, out);
    c.merge(channels, lab);
    c.cvtColor(lab, dst, c.COLOR_Lab2BGR);
  } finally {
    if (L) L.delete();
    blur.delete(); f.delete(); out.delete(); channels.delete(); lab.delete();
  }
}

function applyZeroDCE(c, bgr, dst) {
  const h = bgr.rows, w = bgr.cols, S = 128;
  const small = new c.Mat();
  let blob = null, curves = null;
  try {
    c.resize(bgr, small, new c.Size(S, S), 0, 0, c.INTER_AREA);
    blob = c.blobFromImage(small, 1.0 / 255.0, new c.Size(S, S), new c.Scalar(0, 0, 0), true, false);
    zeroDceNet.setInput(blob);
    curves = zeroDceNet.forward();
    const cData = curves.data32F;
    const plane = S * S;
    const N = w * h;

    const srcD = bgr.data;
    const rCh = new Float32Array(N), gCh = new Float32Array(N), bCh = new Float32Array(N);
    for (let i = 0, j = 0; i < N; i++, j += 3) {
      bCh[i] = srcD[j] / 255.0;
      gCh[i] = srcD[j + 1] / 255.0;
      rCh[i] = srcD[j + 2] / 255.0;
    }

    const up = new c.Mat();
    const dstSize = new c.Size(w, h);
    try {
      for (let step = 0; step < 8; step++) {
        const chTargets = [rCh, gCh, bCh];
        for (let k = 0; k < 3; k++) {
          const chIdx = step * 3 + k;
          const sub = cData.subarray(chIdx * plane, (chIdx + 1) * plane);
          const chMat = c.matFromArray(S, S, c.CV_32FC1, sub);
          try {
            c.resize(chMat, up, dstSize, 0, 0, c.INTER_LINEAR);
            const alpha = up.data32F;
            const imgC = chTargets[k];
            for (let i = 0; i < N; i++) {
              const x = imgC[i];
              imgC[i] = x + alpha[i] * (x * x - x);
            }
          } finally {
            chMat.delete();
          }
        }
      }
    } finally {
      up.delete();
    }

    dst.create(h, w, c.CV_8UC3);
    const outD = dst.data;
    for (let i = 0, j = 0; i < N; i++, j += 3) {
      outD[j] = Math.min(255, Math.max(0, Math.round(bCh[i] * 255.0)));
      outD[j + 1] = Math.min(255, Math.max(0, Math.round(gCh[i] * 255.0)));
      outD[j + 2] = Math.min(255, Math.max(0, Math.round(rCh[i] * 255.0)));
    }
  } finally {
    if (curves) curves.delete();
    if (blob) blob.delete();
    small.delete();
  }
}

function detectYuNet(c, matImg, threshold) {
  const found = new c.Mat();
  const hits = [];
  try {
    yn.setInputSize(new c.Size(matImg.cols, matImg.rows));
    yn.setScoreThreshold(threshold);
    yn.detect(matImg, found);
    for (let i = 0; i < found.rows; i++) {
      const row = found.data32F.subarray(i * 15, i * 15 + 15);
      hits.push({ xywh: [row[0], row[1], row[2], row[3]], score: row[14] });
    }
    hits.sort((a, b) => b.score - a.score);
    return hits;
  } finally {
    found.delete();
  }
}

function detectHaar(c, matImg, minNeighbors) {
  const gray = new c.Mat(), boxes = new c.RectVector();
  const hits = [];
  try {
    c.cvtColor(matImg, gray, c.COLOR_BGR2GRAY);
    haar.detectMultiScale(gray, boxes, 1.1, minNeighbors, 0, new c.Size(24, 24), new c.Size(0, 0));
    for (let i = 0; i < boxes.size(); i++) {
      const { x, y, width, height } = boxes.get(i);
      hits.push({ xywh: [x, y, width, height], score: null });
    }
    return hits;
  } finally {
    boxes.delete();
    gray.delete();
  }
}

function detectSSD(c, matImg, threshold) {
  const h = matImg.rows, w = matImg.cols;
  const resized = new c.Mat();
  let blob = null, dets = null;
  try {
    c.resize(matImg, resized, new c.Size(300, 300));
    blob = c.blobFromImage(resized, 1.0, new c.Size(300, 300), new c.Scalar(104.0, 177.0, 123.0), false, false);
    ssdNet.setInput(blob);
    dets = ssdNet.forward();
    const d = dets.data32F;
    const count = Math.floor(d.length / 7);
    const hits = [];
    for (let i = 0; i < count; i++) {
      const score = d[i * 7 + 2];
      if (score < threshold) continue;
      const x1 = Math.max(0, d[i * 7 + 3] * w);
      const y1 = Math.max(0, d[i * 7 + 4] * h);
      const x2 = Math.min(w, d[i * 7 + 5] * w);
      const y2 = Math.min(h, d[i * 7 + 6] * h);
      const bw = x2 - x1, bh = y2 - y1;
      if (bw > 2 && bh > 2) hits.push({ xywh: [x1, y1, bw, bh], score });
    }
    hits.sort((a, b) => b.score - a.score);
    return hits;
  } finally {
    if (dets) dets.delete();
    if (blob) blob.delete();
    resized.delete();
  }
}

function scorePatchesCNN(c, bgr, boxes) {
  const h = bgr.rows, w = bgr.cols;
  const scores = [];
  for (const [x, y, bw, bh] of boxes) {
    const padX = bw * 0.15, padY = bh * 0.15;
    const x1 = Math.max(0, Math.floor(x - padX));
    const y1 = Math.max(0, Math.floor(y - padY));
    const x2 = Math.min(w, Math.ceil(x + bw + padX));
    const y2 = Math.min(h, Math.ceil(y + bh + padY));
    if (x2 <= x1 + 1 || y2 <= y1 + 1) {
      scores.push(0.0);
      continue;
    }
    const roi = bgr.roi(new c.Rect(x1, y1, x2 - x1, y2 - y1));
    const resized = new c.Mat();
    let blob = null, out = null;
    try {
      c.resize(roi, resized, new c.Size(48, 48), 0, 0, c.INTER_AREA);
      blob = c.blobFromImage(resized, 1.0 / 127.5, new c.Size(48, 48), new c.Scalar(127.5, 127.5, 127.5), true, false);
      rescorerNet.setInput(blob);
      out = rescorerNet.forward();
      const logit = Math.max(-30, Math.min(30, out.data32F[0]));
      scores.push(1.0 / (1.0 + Math.exp(-logit)));
    } finally {
      if (out) out.delete();
      if (blob) blob.delete();
      resized.delete();
      roi.delete();
    }
  }
  return scores;
}

function boxIou(a, b) {
  const ix1 = Math.max(a[0], b[0]), iy1 = Math.max(a[1], b[1]);
  const ix2 = Math.min(a[0] + a[2], b[0] + b[2]), iy2 = Math.min(a[1] + a[3], b[1] + b[3]);
  const inter = Math.max(0, ix2 - ix1) * Math.max(0, iy2 - iy1);
  const union = a[2] * a[3] + b[2] * b[3] - inter;
  return union > 0 ? inter / union : 0;
}

function fuseBranchCandidates(branchDets, iouThr = 0.50) {
  const flat = [];
  for (const [branch, dets] of Object.entries(branchDets)) {
    for (const d of dets) flat.push([branch, d.xywh, d.score]);
  }
  flat.sort((a, b) => b[2] - a[2]);
  const clusters = [];
  for (const [branch, box, score] of flat) {
    let bestIdx = -1, bestIou = iouThr;
    for (let ci = 0; ci < clusters.length; ci++) {
      const ov = boxIou(box, clusters[ci].fused_xywh);
      if (ov >= bestIou) { bestIou = ov; bestIdx = ci; }
    }
    if (bestIdx < 0) {
      clusters.push({ items: [[branch, box, score]], scores: { [branch]: score }, fused_xywh: box.slice() });
    } else {
      const cl = clusters[bestIdx];
      cl.items.push([branch, box, score]);
      cl.scores[branch] = Math.max(cl.scores[branch] || 0, score);
      let wSum = 0;
      for (const it of cl.items) wSum += it[2];
      cl.fused_xywh = [0, 1, 2, 3].map(k => cl.items.reduce((acc, it) => acc + it[1][k] * it[2], 0) / wSum);
    }
  }
  return clusters;
}

function runIAFYuNet(c, bgr, threshold, visualDst) {
  const diag = predictIllumination(c, bgr);
  const pGlare = diag.probs.glare || 0;
  const pDark = (diag.probs.low_light || 0) + (diag.probs.backlight || 0) + (diag.probs.uneven || 0);

  const origAll = detectYuNet(c, bgr, 0.02);
  const before = origAll.filter(d => d.score >= threshold);
  const branchDets = { orig: origAll };
  const activeBranches = ['orig'];
  let claheMat = null, dceMat = null;

  try {
    if (pDark >= 0.25 || diag.label === 'low_light' || diag.label === 'backlight' || diag.label === 'uneven') {
      claheMat = new c.Mat();
      applyClahe(c, bgr, claheMat);
      branchDets.clahe = detectYuNet(c, claheMat, 0.20);
      activeBranches.push('clahe');

      dceMat = new c.Mat();
      applyZeroDCE(c, bgr, dceMat);
      branchDets.dce = detectYuNet(c, dceMat, 0.20);
      activeBranches.push('dce');
    } else if (pGlare < 0.65) {
      claheMat = new c.Mat();
      applyClahe(c, bgr, claheMat);
      branchDets.clahe = detectYuNet(c, claheMat, 0.20);
      activeBranches.push('clahe');
    }

    const clusters = fuseBranchCandidates(branchDets, 0.50);
    const verifyIndices = [], verifyBoxes = [];
    for (let i = 0; i < clusters.length; i++) {
      const cl = clusters[i];
      const sOrig = cl.scores.orig || 0;
      const sEnh = Math.max(cl.scores.clahe || 0, cl.scores.dce || 0);
      const [, , bw, bh] = cl.fused_xywh;
      if (Math.min(bw, bh) >= fusionCfg.cnn_min_size) {
        if ((sOrig === 0 && sEnh >= 0.25) || (sOrig >= 0.25 && sOrig < 0.80 && sEnh > sOrig)) {
          verifyIndices.push(i);
          verifyBoxes.push(cl.fused_xywh);
        }
      }
    }

    const cnnMap = new Map();
    if (verifyBoxes.length > 0) {
      const enhRef = dceMat || claheMat || bgr;
      const scOrig = scorePatchesCNN(c, bgr, verifyBoxes);
      const scEnh = scorePatchesCNN(c, enhRef, verifyBoxes);
      for (let k = 0; k < verifyIndices.length; k++) {
        cnnMap.set(verifyIndices[k], Math.max(scOrig[k], scEnh[k]));
      }
    }

    const after = [];
    for (let i = 0; i < clusters.length; i++) {
      const cl = clusters[i];
      const sOrig = cl.scores.orig || 0;
      const sClahe = cl.scores.clahe || 0;
      const sDce = cl.scores.dce || 0;
      const sEnh = Math.max(sClahe, sDce);
      const cnnS = cnnMap.has(i) ? cnnMap.get(i) : null;
      let score = 0;

      if (sOrig > 0) {
        let baseS = sOrig;
        if (sEnh > sOrig) {
          let boost = fusionCfg.beta_boost * (sEnh - sOrig);
          if (cnnS !== null) boost *= Math.max(0, Math.min(1, (cnnS - 0.20) / 0.70));
          baseS = Math.min(0.999, sOrig + boost);
        }
        if (sClahe >= 0.50 && sDce >= 0.50) baseS = Math.min(0.999, baseS + 0.015);
        score = baseS;
      } else {
        const baseEnh = sEnh * fusionCfg.enh_only_discount;
        if (cnnS !== null) {
          score = (1.0 - fusionCfg.alpha_cnn) * baseEnh + fusionCfg.alpha_cnn * cnnS;
          if (cnnS < 0.35) score *= (0.45 + cnnS);
        } else {
          score = baseEnh * 0.85;
        }
      }
      if (score >= threshold) {
        after.push({ xywh: cl.fused_xywh, score, cnn_score: cnnS });
      }
    }
    after.sort((a, b) => b.score - a.score);

    const visualSrc = (diag.label === 'normal' || diag.label === 'glare') ? bgr : (dceMat || claheMat || bgr);
    visualSrc.copyTo(visualDst);

    return {
      before,
      after,
      diagnosis: {
        label: diag.label,
        label_zh: diag.label_zh,
        probs: diag.probs,
        active_branches: activeBranches,
      },
    };
  } finally {
    if (claheMat) claheMat.delete();
    if (dceMat) dceMat.delete();
  }
}

async function run(c, { pixels, method, detector, threshold }) {
  const t0 = performance.now();
  if (detector === 'ResNet10-SSD') {
    await ensureSSD(c);
  }
  const memory = [];
  const take = v => { memory.push(v); return v; };
  const mat = () => take(new c.Mat());
  try {
    const src = take(c.matFromImageData(pixels));
    const bgr = mat(), enh = mat();
    c.cvtColor(src, bgr, c.COLOR_RGBA2BGR);

    let before, after, diagnosis = null;
    if (detector === 'IAF-YuNet') {
      if (!zeroDceNet || !rescorerNet || !routerCfg) {
        self.postMessage({ error: '自训练权重（zero_dce_wider.onnx / face_rescorer_cnn.onnx / illum_router.json）尚未上传至仓库 docs/ 目录；请上传这 3 个权重后刷新启用 IAF-YuNet，当前可先体验 YuNet / ResNet10-SSD / Haar。' });
        return;
      }
      const res = runIAFYuNet(c, bgr, threshold, enh);
      before = res.before;
      after = res.after;
      diagnosis = res.diagnosis;
    } else {
      if (method === 'ZeroDCE' && !zeroDceNet) {
        self.postMessage({ error: 'Zero-DCE++ 权重（zero_dce_wider.onnx）尚未上传至仓库 docs/ 目录；当前可先选择 Gamma / CLAHE / Retinex 体验。' });
        return;
      }
      if (method === 'Gamma') {
        const lut = take(c.matFromArray(1, 256, c.CV_8UC1, Array.from({ length: 256 }, (_, i) => Math.round(255 * Math.pow(i / 255, 0.45)))));
        c.LUT(bgr, lut, enh);
      } else if (method === '原图') {
        bgr.copyTo(enh);
      } else if (method === 'CLAHE') {
        applyClahe(c, bgr, enh);
      } else if (method === 'Retinex') {
        applyRetinex(c, bgr, enh);
      } else if (method === 'ZeroDCE') {
        applyZeroDCE(c, bgr, enh);
      } else {
        bgr.copyTo(enh);
      }

      const detect = m => {
        if (detector === 'YuNet') return detectYuNet(c, m, threshold);
        if (detector === 'ResNet10-SSD') return detectSSD(c, m, threshold);
        return detectHaar(c, m, threshold);
      };
      before = detect(bgr);
      after = method === '原图' ? before : detect(enh);
    }

    const rgba = mat();
    c.cvtColor(enh, rgba, c.COLOR_BGR2RGBA);
    const data = new Uint8ClampedArray(rgba.data);
    const elapsed_ms = Math.round(performance.now() - t0);
    self.postMessage({ before, after, data, diagnosis, elapsed_ms }, [data.buffer]);
  } finally {
    for (const item of memory.reverse()) item.delete();
  }
}
