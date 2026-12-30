'use strict';
const $ = id => document.getElementById(id);
function show(id, value) {
  const t = String(value ?? '—');
  if ($(id).textContent !== t) $(id).textContent = t;
}
const fmt = n => Number.isFinite(n) ? n.toFixed(3) : '—';
const ms = n => Number.isFinite(n) ? Math.round(n)+' ms' : '—';
const pct = n => Number.isFinite(n) ? (n*100).toFixed(1)+'%' : '—';
let historyData=[], packet=null, lastSeen=0, online=false, busy=false, registryKey='', eventKey='';
let image=null, imageMeta=null, reading=false, epoch=0;
const cpu=x=>x?.join(',') || '继承';
const cells = new Map();
function diagnostic(name, value){
  if(!cells.has(name)){
    const el=$('diagnostics').appendChild(document.createElement('div'));
    el.textContent=name;
    cells.set(name,el.appendChild(document.createElement('b')));
  }
  const node=cells.get(name);
  if(node.textContent!==value) node.textContent=value;
}

const trackingButtons=document.querySelectorAll('[data-tracking]');
for(const btn of trackingButtons) btn.onclick=()=>send('tracking',btn.dataset.tracking);

async function send(action, value){
  if(busy && action!=='stop') return;
  busy=true;
  controls();
  $('notice').hidden=true;
  try{
    const r=await fetch(controlEndpoint,{method:'POST',headers:{'Content-Type':'application/json','X-Follow-Request':'control'},
      body:JSON.stringify({action,value}),signal:AbortSignal.timeout(2000)});
    const data=await r.json();
    if(!r.ok) throw new Error(data.message);
  }catch(error){
    show('notice','操作未确认 · '+error.message);
    $('notice').hidden=false;
  }finally{
    busy=false;
    controls();
  }
}
function surface(c){
  const width=c.clientWidth, height=c.clientHeight, scale=Math.min(devicePixelRatio||1,2);
  if(!width || !height) return null;
  if(c.width!==Math.round(width*scale)||c.height!==Math.round(height*scale)){
    c.width=Math.round(width*scale); c.height=Math.round(height*scale);
  }
  const g=c.getContext('2d');
  g.setTransform(scale,0,0,scale,0,0);
  g.clearRect(0,0,width,height);
  return {g,width,height};
}
async function pullImage(){
  if(reading)return;
  reading=true;
  const generation=epoch;
  try{
    const res=await fetch('/live.jpg',{cache:'no-store',signal:AbortSignal.timeout(1800)});
    if(!res.ok) throw Error();
    const bitmap=await createImageBitmap(await res.blob());
    if(generation!==epoch){bitmap.close();return}
    image?.close();
    image=bitmap;
    imageMeta=JSON.parse(res.headers.get('X-Tracking'));
    drawCamera();
  }catch{show('label','图像暂不可用')}
  finally{reading=false}
}
function drawCamera(){
  const area=surface($('camera'));
  if(!area || !online)return;
  const {g,width:w,height:h}=area,s=packet,demo=s.motion?.demo;
  if((demo&&!s.size)||(!demo&&!imageMeta)){show('label','等待相机图像');return}
  const [iw,ih]=demo?s.size:imageMeta.size;
  const scale=Math.min(w/iw,h/ih), x=(w-scale*iw)/2,y=(h-scale*ih)/2;
  g.save();g.translate(x,y);g.scale(scale,scale);
  if(!demo)g.drawImage(image,0,0,iw,ih);
  else{
    g.fillStyle='#101d2b';g.fillRect(0,0,iw,ih);
    g.strokeStyle='#1d3042';g.lineWidth=1/scale;
    g.beginPath();
    for(let i=0;i<=iw;i+=50){g.moveTo(i,0);g.lineTo(i,ih)}
    for(let i=0;i<=ih;i+=50){g.moveTo(0,i);g.lineTo(iw,i)}
    g.stroke();
    if(s.valid){
      const [a,b,c,d]=s.raw_box;
      g.save();g.translate((a+c)/2,b);g.scale((d-b)/250,(d-b)/250);
      g.fillStyle=g.strokeStyle='#6c869f';
      g.beginPath();g.arc(0,25,20,0,Math.PI*2);g.fill();
      g.lineWidth=20;g.lineCap='round';g.lineJoin='round';
      g.beginPath();g.moveTo(0,60);g.lineTo(0,146);g.lineTo(-21,234);g.moveTo(0,146);g.lineTo(21,234);
      g.moveTo(-34,126);g.lineTo(-22,68);g.lineTo(22,68);g.lineTo(34,126);g.stroke();
      g.restore();
    }
  }
  g.fillStyle='rgba(105,227,187,.09)';g.fillRect(.45*iw,0,.10*iw,ih);
  g.strokeStyle='rgba(220,239,255,.55)';g.lineWidth=1/scale;g.setLineDash([6/scale,5/scale]);
  g.beginPath();g.moveTo(iw/2,0);g.lineTo(iw/2,ih);g.stroke();
  function box(bounds,color,dash){
    if(!bounds)return;
    const [a,b,c,d]=bounds;
    g.strokeStyle=color;g.lineWidth=2/scale;g.setLineDash(dash?[7/scale,5/scale]:[]);
    g.strokeRect(a,b,c-a,d-b);
  }
  box(demo?s.raw_box:imageMeta.raw_box,'#7abaff',false);
  if(s.valid && iw===s.size[0] && ih===s.size[1])box(s.pred_box,'#69e3bb',true);
  g.restore();
  show('label',(demo?'模拟目标':('图像 #'+imageMeta.frame))+(s.valid?
    (s.state==='coasting'?' · KF 预测 #'+s.frame:s.measurement==='yolo'?' · YOLO → KF':' · Track → KF'):s.state==='lost'?' · 目标丢失':' · 等待目标'));
}

function subscribe(render, disconnect, redraw){
  const stream=new EventSource('/events');
  stream.onmessage=e=>render(JSON.parse(e.data));
  stream.onerror=disconnect;
  setInterval(()=>{if(online&&performance.now()-lastSeen>1500)disconnect()},500);
  window.addEventListener('resize',()=>{drawCamera();redraw()});
}
