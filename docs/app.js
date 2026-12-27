const $=id=>document.getElementById(id);
const CDN_LAB='https://cdn.jsdelivr.net/gh/muliuqing999/face-light-lab@main/docs/';
const scenes={
 backlight:{title:'逆光',model:'Haar',method:'CLAHE',threshold:5,observe:'背景亮、脸部暗。比较两侧的眉眼，看看局部增强或 IAF-YuNet 改进后的人脸框变化。'},
 low:{title:'低照度',model:'Haar',method:'ZeroDCE',threshold:5,observe:'整张照片都偏暗。观察自训练 Zero-DCE++（27.6 KB）或 Gamma 如何帮助检测器恢复人脸框。'},
 glare:{title:'局部强光',model:'YuNet',method:'Retinex',threshold:.70,observe:'脸上部分区域已过曝。先看单尺度 Retinex 导致的漏检，再把检测器切为“IAF-YuNet (改进)”观察锚点保底效果。'},
 uneven:{title:'光照不均',model:'IAF-YuNet',method:'Adaptive',threshold:.70,observe:'左右脸亮度不同。IAF-YuNet 的光照路由器会自动识别“光照不均”并激活原图+CLAHE+Zero-DCE++ 三分支融合。'},
 dark:{title:'暗光阈值实验',model:'YuNet',method:'ZeroDCE',threshold:.90,observe:'0.06× 极暗样例：先看 0.90 阈值下原图（0.872 被过滤）与自训练 Zero-DCE++（0.927 检出）对照，也可切 Gamma（0.918）或调至 0.70。'}
};
const buttons=Array.from(document.querySelectorAll('[data-scene]'));
let ready=false,busy=false,loading=false,source=null,last=null,scene=null,pending=false,lastNonIafMethod='CLAHE';

function note(s){$('status').textContent=s}

function syncMethodLock(){
 const isIaf=$('model').value==='IAF-YuNet';
 const mSel=$('method');
 const adaptOpt=mSel.querySelector('option[value="Adaptive"]');
 if(isIaf){
  if(mSel.value!=='Adaptive')lastNonIafMethod=mSel.value;
  adaptOpt.hidden=false;
  mSel.value='Adaptive';
  mSel.disabled=true;
 }else{
  adaptOpt.hidden=true;
  if(mSel.value==='Adaptive')mSel.value=lastNonIafMethod||'CLAHE';
  mSel.disabled=busy||loading;
 }
}

function enable(){
 $('run').disabled=!ready||!source||busy||loading;
 $('run').textContent=busy?'检测中…':ready?(loading?'正在载入照片…':'开始检测'):'正在准备模型…';
 for(const id of ['choose','restore','model','threshold','auto','legacy'])$(id).disabled=busy||loading;
 for(const btn of buttons)btn.disabled=busy||loading;
 syncMethodLock();
}

function draw(id,img,boxes=[]){
 const el=$(id),w=el.width=img.width,h=el.height=img.height,ctx=el.getContext('2d');
 ctx.putImageData(img,0,0);
 const size=Math.max(13,Math.round(w*.041));
 ctx.font='bold '+size+'px sans-serif';
 for(const {xywh:[x,y,bw,bh],score} of boxes){
  ctx.strokeStyle='#162e38';ctx.lineWidth=Math.max(4,w/85);ctx.strokeRect(x,y,bw,bh);
  ctx.lineWidth=Math.max(2,w/150);
  ctx.strokeStyle=ctx.fillStyle='#ffe538';ctx.strokeRect(x,y,bw,bh);
  if(score!=null){
   const s=score.toFixed(3),cw=ctx.measureText(s).width+8,tx=Math.max(0,Math.min(w-cw,x)),ty=Math.max(0,y-size-7);
   ctx.fillRect(tx,ty,cw,size+6);ctx.fillStyle='#182b31';ctx.fillText(s,tx+4,ty+size);
  }
 }
}

let worker;
try{worker=new Worker('worker.js?v=8')}catch(e){note('当前浏览器无法启动后台检测，请用最新版 Chrome、Edge 或 Safari 打开。')}

if(worker){
 worker.onerror=e=>{busy=false;enable();note('模型文件未能加载，请刷新网页重试。');console.error(e)};
 worker.onmessage=({data:d})=>{
  if(d.status){note(d.status);return}
  if(d.ready){ready=true;enable();if(source&&pending){pending=false;detect()}else note('浏览器端模型已就绪，点击“开始检测”。');return}
  busy=false;enable();
  if(d.fatal){ready=false;enable();return note('模型文件未能加载：'+(d.error||'请检查网络后刷新。'))}
  if(d.error)return note(d.error);
  const {detector,method,threshold}=last;
  draw('left',source,d.before);
  draw('right',new ImageData(d.data,source.width,source.height),d.after);
  $('leftLabel').textContent=detector==='IAF-YuNet'?'基线（YuNet 原图）':'增强前';
  $('treatment').textContent=detector==='IAF-YuNet'?'IAF-YuNet 改进后':(method==='原图'?'不增强':(method==='ZeroDCE'?'Zero-DCE++ 增强后':method+' 增强后'));
  $('a').textContent=d.before.length+' 个框';
  $('b').textContent=d.after.length+' 个框';
  if(d.diagnosis){
   const br=(d.diagnosis.active_branches||[]).join(' + ');
   const topProb=d.diagnosis.probs&&d.diagnosis.probs[d.diagnosis.label]!=null?(d.diagnosis.probs[d.diagnosis.label]*100).toFixed(1)+'%':'';
   $('diag').innerHTML='<strong>光照路由器实时诊断：</strong>'+d.diagnosis.label_zh+(topProb?'（置信度 '+topProb+'）':'')+' · 激活分支：<code>'+br+'</code> · 浏览器耗时 '+d.elapsed_ms+' ms';
   $('diag').hidden=false;
  }else{
   $('diag').hidden=true;
  }
  Object.assign(last,{width:source.width,height:source.height,before:d.before,after:d.after,diagnosis:d.diagnosis||null,elapsed_ms:d.elapsed_ms});
  $('export').hidden=false;
  const paramStr=detector==='Haar'?'最少邻居数 '+threshold:'阈值 '+threshold.toFixed(2);
  const methodStr=method==='Adaptive'?'自适应融合':(method==='ZeroDCE'?'Zero-DCE++':method);
  const delta=d.after.length>d.before.length?'右侧多检出 '+(d.after.length-d.before.length)+' 个候选框，请核对位置。':
              d.after.length<d.before.length?'右侧候选框减少 '+(d.before.length-d.after.length)+' 个，请检查是否存在漏检或误检抑制。':
              '两侧框数相同，可比较框的位置与分数变化（耗时 '+d.elapsed_ms+' ms）。';
  note(detector+' · '+paramStr+' · '+methodStr+'　'+delta);
 };
}

function detect(){
 if(!ready||!source||busy||loading)return;
 const detector=$('model').value;
 const method=detector==='IAF-YuNet'?'Adaptive':$('method').value;
 const threshold=Number($('threshold').value);
 last={scene:scene||'custom',detector,method,threshold};
 busy=true;enable();$('export').hidden=true;$('diag').hidden=true;
 note('正在浏览器端对比两幅画面…');
 const copy=new Uint8ClampedArray(source.data);
 worker.postMessage({pixels:new ImageData(copy,source.width,source.height),detector,method,threshold},[copy.buffer]);
}

async function decodeWithFallback(primarySrc, fallbackSrc){
 const tryOne=async u=>{const im=new Image();im.crossOrigin='anonymous';im.src=u;await im.decode();return im};
 try{return await tryOne(primarySrc)}catch(_){if(fallbackSrc)return await tryOne(fallbackSrc);throw _}
}

function sample(key,force=false){
 const file=key==='dark'?'astronaut_dark.png':key+'.png';
 return change(file,scenes[key].title+' · 模拟样例',key,force||$('auto').checked,CDN_LAB+file);
}

async function change(src,name,key=null,applyPreset=false,fallbackSrc=null){
 if(busy||loading)return;
 loading=true;enable();$('diag').hidden=true;
 try{
  const im=await decodeWithFallback(src,fallbackSrc);
  if(Math.min(im.naturalWidth,im.naturalHeight)<32)throw new Error('尺寸过小');
  const ratio=Math.min(1,960/Math.max(im.naturalWidth,im.naturalHeight));
  const c=document.createElement('canvas');
  c.width=Math.max(1,Math.round(im.naturalWidth*ratio));
  c.height=Math.max(1,Math.round(im.naturalHeight*ratio));
  const ctx=c.getContext('2d',{willReadFrequently:true});
  ctx.drawImage(im,0,0,c.width,c.height);
  source=ctx.getImageData(0,0,c.width,c.height);
  scene=key;
  if(applyPreset&&key){
   const preset=scenes[key];
   $('model').value=preset.model;
   if(preset.method!=='Adaptive')lastNonIafMethod=preset.method;
   $('method').value=preset.method;
   settings(preset.threshold,false);
  }
  for(const btn of buttons)btn.setAttribute('aria-pressed',btn.dataset.scene===key);
  $('legacy').setAttribute('aria-pressed',key==='dark');
  $('observe').textContent=key?scenes[key].observe:'请核对黄色框是否落在人脸上；可切换“IAF-YuNet (改进)”查看光照路由器实时诊断。';
  $('title').textContent=name;
  draw('left',source,[]);draw('right',source,[]);
  $('export').hidden=true;$('a').textContent=$('b').textContent='';$('treatment').textContent='等待检测';
  loading=false;enable();
  if(ready)detect();else{pending=true;note('样图已载入，正在等待浏览器端模型准备完成…')}
 }catch(e){
  note(key?'样例加载失败。':'图片无法解码或尺寸过小，请选择另一张 JPG 或 PNG 照片。');
 }finally{
  loading=false;enable();
  if(src.startsWith('blob:'))URL.revokeObjectURL(src);
 }
}

$('choose').onclick=()=>$('file').click();
$('file').onchange=()=>{
 const f=$('file').files[0];$('file').value='';if(!f)return;
 if(f.size>60*1024*1024)return note('文件超过 60 MB，请先压缩后再试。');
 change(URL.createObjectURL(f),'我的照片（'+f.name+'）');
};

function settings(value,notify=true){
 const det=$('model').value;
 const isHaar=det==='Haar';
 const defVal=isHaar?5:(det==='ResNet10-SSD'?.50:.70);
 Object.assign($('threshold'),isHaar?{min:'1',max:'12',step:'1',value:value??defVal}:{min:'.05',max:'.95',step:'.05',value:value??defVal});
 $('th').textContent=isHaar?'最少邻居数':'分数阈值';
 $('tip').textContent=
  det==='IAF-YuNet'?'改进算法：自训练光照路由器门控 + WBF 多分支融合 + 48×48 难负样本重打分 CNN（验证标定默认 0.70）。':
  det==='ResNet10-SSD'?'经典单阶段深度卷积检测器（300×300，首次使用时自动加载约 10.7 MB 权重），推荐默认阈值 0.50。':
  det==='YuNet'?'分数阈值越高，保留人脸框的条件越严格（评测基准为 0.70）。':
  '最少邻居数越大，就需要更多位置相近的候选框，才能保留一个检测框。';
 syncMethodLock();
 changed(notify);
}

function changed(notify=true){
 const isHaar=$('model').value==='Haar';
 $('value').textContent=Number($('threshold').value).toFixed(isHaar?0:2);
 if(notify&&ready&&!busy&&!loading){
  $('export').hidden=true;
  note('参数已调整。点击“开始检测”更新画面，当前仍显示上一次的结果。');
 }
}

$('threshold').oninput=()=>changed(true);
$('method').onchange=()=>changed(true);
$('model').onchange=()=>settings();
$('run').onclick=()=>detect();
for(const btn of buttons)btn.onclick=()=>sample(btn.dataset.scene);
$('legacy').onclick=()=>sample('dark',true);
$('restore').onclick=()=>{$('auto').checked=true;sample('backlight',true)};

function save(blob,name){
 const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download=name;document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(a.href),30000);
}
$('save').onclick=()=>{
 if(!last)return;
 const c=document.createElement('canvas'),w=$('left').width,h=$('left').height;c.width=2*w;c.height=h;
 const g=c.getContext('2d');g.drawImage($('left'),0,0);g.drawImage($('right'),w,0);
 c.toBlob(b=>save(b,'face-comparison.png'));
};
$('json').onclick=()=>last&&save(new Blob([JSON.stringify(last,null,2)],{type:'application/json'}),'detections.json');

function tab(movie){
 $('images').setAttribute('aria-pressed',!movie);$('movies').setAttribute('aria-pressed',movie);
 $('experiment').hidden=movie;$('film').hidden=!movie;
 if(movie)$('video').play().catch(()=>{});else $('video').pause();
}
$('movies').onclick=()=>tab(true);$('images').onclick=()=>tab(false);

function setFilmPreset(useIaf,useCdnGamma=false){
 $('vidIaf').setAttribute('aria-pressed',useIaf);
 $('vidGamma').setAttribute('aria-pressed',!useIaf);
 const src=useIaf?'video_export_iaf.mp4':(useCdnGamma?CDN_LAB+'video_export.mp4':'video_export.mp4');
 const dl=useIaf?'video_export_iaf.mp4':'video_export.mp4';
 $('video').src=src;
 $('videoDownload').href=src;$('videoDownload').download=dl;
 $('filmDesc').textContent=useIaf?
  '左边是 YuNet 原图基线，右边是本文改进的 IAF-YuNet（自训练光照路由器 + CLAHE/Zero-DCE++ + 难负样本重打分 CNN）。播放到极暗帧时，观察两侧的黄色框。':
  '左边是原始画面，右边经过 Gamma 增强。播放到画面变暗时，观察两侧的黄色框。';
 $('filmMeta').textContent=useIaf?
  'IAF-YuNet（改进算法） · 阈值 0.70 · 48 帧 · 基线 31 帧 → 改进 33 帧':
  'YuNet + Gamma · 阈值 0.70 · 48 帧 · 4 秒';
 $('video').play().catch(()=>{});
}
$('vidIaf').onclick=()=>setFilmPreset(true);
$('vidGamma').onclick=()=>setFilmPreset(false);
$('video').onerror=()=>{
 const cur=$('video').getAttribute('src')||'';
 if(cur==='video_export_iaf.mp4'){
  setFilmPreset(false,true);
  $('filmMeta').textContent='YuNet + Gamma · 阈值 0.70 · 48 帧（上传 video_export_iaf.mp4 到 docs/ 后自动启用 IAF-YuNet 对比视频）';
 }else if(cur==='video_export.mp4'){
  setFilmPreset(false,true);
 }
};

$('share').onclick=async()=>{
 const url=location.origin+location.pathname+(scene?'?scene='+scene:'');
 try{
  await navigator.clipboard.writeText(url);$('share').textContent='链接已复制';setTimeout(()=>$('share').textContent='分享网页',2200);
 }catch(e){prompt('复制下方链接',url)}
};

const startScene=new URLSearchParams(location.search).get('scene');
sample(Object.hasOwn(scenes,startScene)?startScene:'backlight',true);
