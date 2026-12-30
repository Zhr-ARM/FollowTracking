'use strict';
const controlEndpoint='/vision/control';
const labels={waiting:'等待目标',tracking:'追踪中',predicted:'追踪中',coasting:'KF 预测',lost:'目标丢失'};
const plot=$('vision-plot');

function controls(){
  const m=packet?.vision;
  for(const btn of trackingButtons){
    btn.disabled=!online || busy || !m || !!m.pending_tracking || btn.dataset.tracking===m.tracking;
    btn.setAttribute('aria-pressed',String(btn.dataset.tracking===m?.tracking));
  }
}

function drawTrend(){
  const area=surface(plot);
  if(!area || !historyData.length) return;
  const {g,width:w,height:h}=area, end=historyData.at(-1).t;
  g.lineWidth=1; g.strokeStyle='#253c50';
  for(const y of [12,h/2,h-12]){g.beginPath();g.moveTo(0,y);g.lineTo(w,y);g.stroke()}
  for(const [key,color] of [['error','#7abaff'],['height','#69e3bb']]){
    g.strokeStyle=color; g.lineWidth=2; g.beginPath();
    let gap=true;
    for(const d of historyData){
      if(!Number.isFinite(d[key])){gap=true;continue}
      const x=w-(end-d.t)*w/10,y=h/2-d[key]*(h/2-12);
      if(gap)g.moveTo(x,y);else g.lineTo(x,y);
      gap=false;
    }
    g.stroke();
  }
}

function render(s){
  const m=s.vision;
  if(!m) return disconnect();
  packet=s; online=true; lastSeen=performance.now();
  $('tracking').hidden=$('tracking-hint').hidden=false;
  show('tracking-hint',m.pending_tracking?'正在切换追踪模式…':
    m.tracking==='largest'?'自动追踪画面中人体框最大的人，目标可能随场景变化。':'举手左右挥动，选定追踪目标。');
  controls();
  show('conn','纯视觉模式');
  show('phase',labels[s.state]||s.state);
  show('elapsed',s.frame==null?'':'#'+s.frame);
  show('reason','仅视觉采集、检测与追踪，未连接运控');
  $('banner').style.setProperty('--status',s.valid?'var(--mint)':'var(--blue)');
  show('foot','纯视觉模式 · 不发送运动指令');
  show('source',s.backend+' · '+(s.size?.join(' × ')||'—'));
  show('offset',s.valid?'水平偏差 '+fmt(s.ex_left):labels[s.state]);
  show('raw',pct(s.valid?s.raw_height:null));
  show('pred',pct(s.valid?s.height_ratio:null));
  show('used',fmt(s.ex_left)); show('age',ms(s.age_ms));
  show('health',(s.publish_hz??'—')+' Hz');
  diagnostic('视觉发布 / 间隔 P95',(s.publish_hz??'—')+' Hz / '+ms(s.p95));
  diagnostic('观测来源',s.measurement||'—');
  diagnostic('处理 / 追踪',ms(s.processing_ms)+' / '+ms(s.track_ms));
  diagnostic('距上次观测',ms(s.silence_ms));
  diagnostic('水平速度',s.valid?fmt(s.vx_px_s)+' px/s':'—');
  diagnostic('框高变化率',s.valid?fmt(s.height_rate)+'/s':'—');
  const t=s.t_mono_s;
  if(t<historyData.at(-1)?.t)historyData=[];
  historyData.push({t,error:s.valid?s.ex_left:null,height:s.valid?s.height_ratio:null});
  while(historyData.length && historyData[0].t<t-10)historyData.shift();
  drawTrend();drawCamera();
  if(s.images.live!=null && imageMeta?.frame!==s.images.live)pullImage();
}

function disconnect(){
  online=false;epoch++;controls();
  image?.close();image=imageMeta=null;
  show('conn','连接中断 · 重连中');show('phase','实时状态未知');show('reason','视觉数据已停止更新');
  show('label','画面中断');surface($('camera'));
  for(const id of ['age','raw','pred','used','health','offset','elapsed','source'])show(id,'—');
  for(const cell of cells.values())cell.textContent='—';
  historyData=[];surface(plot);
}

subscribe(render, disconnect, drawTrend);
