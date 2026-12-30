'use strict';
const controlEndpoint='/follow/control';
const grippers = new Map([
  ['teleop_loco_gripper','夹爪版 · 纯下肢'],
  ['teleop_pose_gripper','夹爪版 · 全身姿态']
]);
const policy = name => grippers.get(name) || (name==='default' ? '默认行走 · walkgetup' : name==='walk' ? '纯行走 · walk' : name);
const phases = {IDLE:'待机',WAIT_STATUS:'等待新状态',WAIT_TARGET:'等待目标',WAIT_GAIT:'等待步态',ALIGNING:'原地对准',
  FOLLOWING:'跟随中',HOLDING:'保持距离',LOST:'目标丢失',STOPPING:'停止中',FAULT:'运控异常'};
const axes = ['vx','vy','vtheta'];
// Translate physical commands and normalized board requests with the same
// precision as the speed table. Keep waiting and missing data distinct from zero.
function directionSigns(v){
  const values=axes.map((key,i)=>Array.isArray(v)?v[i]:v?.[key]);
  return values.every(Number.isFinite)?values.map(n=>Math.sign(Number(n.toFixed(4)))):null;
}

function motionLabel([x,y,w]){
  if(!x&&!y&&!w)return '■ 停止';
  if(!x&&!y)return w>0?'↶ 原地左转':'↷ 原地右转';
  const parts=[];
  if(x)parts.push(x>0?'前进':'后退');
  if(y)parts.push(y>0?'左移':'右移');
  if(w)parts.push(w>0?'左转':'右转');
  const arrow=x>0?(y>0?'↖':y<0?'↗':'↑'):x<0?(y>0?'↙':y<0?'↘':'↓'):y>0?'←':'→';
  return arrow+' '+parts.join('＋');
}

function renderDirection(id,velocity,status){
  const signs=status?null:directionSigns(velocity);
  const label=status||(signs?motionLabel(signs):'未知');
  const value=$(id);
  show(id,label);
  const tone=label==='未知'||label==='待机'?'idle':label.includes('停止')?'stop':'moving';
  if(value.dataset.tone!==tone)value.dataset.tone=tone;
  const lamps=$(id+'-lamps');
  if(!lamps)return;
  const [x,,yaw]=signs||[0,0,0];
  const lit=[x>0,x<0,yaw>0,yaw<0];
  for(let i=0;i<lit.length;i++)lamps.children[i].toggleAttribute('data-lit',lit[i]);
}

function showDirections(prefix,desired,effective,state={}){
  const status=state.offline||state.motion_exited?'未知':state.stopping?'停止中':
    state.running===false?'待机':'';
  renderDirection(prefix+'intent-action',desired,status);
  renderDirection(prefix+'effective-action',state.offline?null:effective);
}

const stages = ['控制器期望','平滑后','适配器输出','实际下发','板端回读','板端有效指令','模型斜坡输入'];
const pipeline = stages.map((title,i)=>{
  const row=$('pipeline').insertRow();
  const cell=row.insertCell();
  cell.textContent=title;
  if(i>=2 && i<=4) cell.appendChild(document.createElement('small')).textContent='归一化';
  return axes.map(()=>row.insertCell());
});
const charts = axes.map((axis,i)=>{
  const fig=document.createElement('figure');
  const caption=fig.appendChild(document.createElement('figcaption'));
  caption.textContent=['前进 vx · m/s','横移 vy · m/s','转向 ω · rad/s'][i];
  const value=caption.appendChild(document.createElement('b'));
  const canvas=fig.appendChild(document.createElement('canvas'));
  canvas.setAttribute('aria-label', caption.textContent);
  $('graphs').appendChild(fig);
  return {axis,value,canvas};
});
function controls(){
  const m=packet?.motion;
  const canStart=online && !busy && m?.can_start && !m.pending_tracking;
  for(const btn of trackingButtons){
    btn.disabled=!online || busy || !m || m.running || m.stopping || !!m.pending_tracking ||
      m.state==='FAULT' || btn.dataset.tracking===m.tracking;
    btn.setAttribute('aria-pressed',String(btn.dataset.tracking===m?.tracking));
  }
  $('policy').disabled=!(online && !busy && (m?.can_select ?? m?.can_start));
  $('start').disabled=!canStart || !$('policy').value || $('policy').selectedOptions[0]?.disabled;
  $('stop').disabled=!m?.controllable || (!m.running && !m.stopping && online);
}
$('start').onclick=()=>{
  if(packet?.motion.standby && !confirm('确认启动实机跟随？请在现场确认站立、控制权和急停。'))return;
  send('start',$('policy').value);
};
$('stop').onclick=()=>send('stop');
$('policy').onchange=e=>send('select',e.target.value);
const scenes=document.querySelectorAll('[data-scene]');
for(const button of scenes) button.onclick=()=>send('scene',button.dataset.scene);

function render(s){
  const m=s.motion, b=m.board, stale=m.status_stale;
  packet=s;
  online=true;
  lastSeen=performance.now();
  $('simulation').hidden=!m.demo;
  $('tracking').hidden=$('tracking-hint').hidden=m.demo || !m.tracking;
  show('tracking-hint',m.pending_tracking?'正在切换追踪模式…':
    m.tracking==='largest'?'自动跟随画面中人体框最大的人，目标可能随场景变化。':'举手左右挥动，选定跟随目标。');
  for(const btn of scenes) btn.setAttribute('aria-pressed',String(btn.dataset.scene===m.scene));
  show('conn',m.demo?'离线演示 · 模拟数据':s.live?'实机模式':s.neutral?'站立预览':'仅预览');
  $('conn').style.color=s.live?'var(--amber)':'var(--blue)';
  const state=m.state;
  $('banner').style.setProperty('--status',state==='FAULT'?'var(--red)':
    ['LOST','WAIT_GAIT','STOPPING'].includes(state)?'var(--amber)':state==='FOLLOWING'?'var(--mint)':'var(--blue)');
  show('phase',(phases[state]||state)+' · '+state);
  show('elapsed',m.duration.toFixed(1)+' s');
  const reason=state==='IDLE' && !stale && m.start_blocker ? m.start_blocker : m.reason;
  show('reason',(m.controllable?'':'仅计算 · ')+reason+(stale?' · 板端数据过期':''));
  show('foot',m.demo?'内存模拟板端与目标，不连接相机或机器人。':
    s.live?'停止跟随会请求零速并尝试返回站立，电机仍可能使能。关闭网页不会停止跟随。':
    '当前页面不会下发速度或切换模型。');
  const key=JSON.stringify(m.gaits);
  if(key!==registryKey){
    registryKey=key;
    $('policy').replaceChildren(...m.gaits.map(g=>{
      const opt=new Option(policy(g.name)+(g.unavailable?' · '+g.unavailable:''),g.name);
      opt.disabled=!!g.unavailable;
      return opt;
    }));
  }
  if(!busy) $('policy').value=m.selected;
  const gait=m.gaits.find(g=>g.name===m.selected);
  show('limits',gait?.limits.vx ? 'vx '+gait.limits.vx.join(' ~ ')+' m/s · vy '+gait.limits.vy.join(' ~ ')+
    ' m/s · ω '+gait.limits.vtheta.join(' ~ ')+' rad/s'+(gait.pure_turn_deadzone?' · 纯转死区参考 '+gait.pure_turn_deadzone+' rad/s':''):'—');
  const trace=b.demo_onnx;
  $('policy-status').hidden=!grippers.has(m.selected);
  if(grippers.has(m.selected)){
    const about=m.selected==='teleop_pose_gripper'?'含躯干姿态输入':'上身独立控制';
    let detail=m.selected+' · '+about+' · 夹爪开合独立';
    if(!stale && trace && trace.name===m.selected){
      detail+=' · ONNX '+trace.inputs+' → '+trace.outputs;
      detail+=trace.steps?' · 已推理 '+trace.steps+' 次 · '+trace.inference_ms.toFixed(3)+' ms':' · 初始姿态过渡中';
    }
    show('policy-status',detail);
  }
  show('active',stale?'状态过期':b.active?policy(b.active):b.mode?'未激活':'未连接');
  show('mode',b.mode);
  show('ready',stale?'状态过期':b.ready?'步态就绪':b.blockers?.join(' · ')||'待确认');
  controls();
  $('pipeline').lastElementChild.hidden=!b.ramped || stale;
  $('pipeline').rows[5].style.color=b.ramped?'':'var(--mint)';
  show('frame',m.frame?'控制帧 #'+m.frame:'等待控制帧');
  show('source',m.demo?'场景模拟':(s.backend||'—')+' · '+(s.size?.join(' × ')||'—'));
  show('offset',s.valid?'水平偏差 '+fmt(s.ex_left):s.state==='lost'?'目标丢失':'等待目标');
  show('raw',pct(s.valid?s.raw_height:null));
  show('pred',pct(s.valid?s.height_ratio:null));
  show('used',pct(m.height));
  show('age',ms(s.age_ms));
  const values=[m.desired,m.limited,m.normalized,m.sent,stale?null:b.requested,stale?null:b.effective,stale?null:b.ramped];
  showDirections('',m.desired,stale?null:b.effective,{
    running:m.controllable?m.running:undefined,stopping:m.stopping,motion_exited:s.motion_exited
  });
  pipeline.forEach((row,i)=>row.forEach((cell,j)=>{
    const text=fmt(values[i]?.[i===6?j:axes[j]]);
    if(cell.textContent!==text) cell.textContent=text;
  }));
  const gap=m.gap, cycle=m.cycle;
  show('health','指令间隔 '+ms(gap.last)+' · 板端状态距今 '+ms(m.status_age_ms));
  diagnostic('控制周期 P95 / P99 / 最大', [cycle.p95,cycle.p99,cycle.maximum].map(ms).join(' / '));
  diagnostic('指令间隔 P95 / P99 / 最大',[gap.p95,gap.p99,gap.maximum].map(ms).join(' / '));
  diagnostic('最近发送距今 / 状态 RTT',ms(m.sent_age_ms)+' / '+ms(b.rtt_ms));
  diagnostic('控制采样帧龄 / 板端推理',ms(m.age_ms)+' / '+ms(b.inference_ms));
  diagnostic('视觉发布 / 间隔 P95',(s.publish_hz??'—')+' Hz / '+ms(s.p95));
  diagnostic('CPU 视觉 / 推理 / 运控',[m.cpu.vision,m.cpu.inference,m.cpu.motion].map(cpu).join(' / '));
  diagnostic('最小电压 / 最高舵机温度',stale||!b.mode?'—':(b.battery??'—')+' V / '+(b.temperature??'—')+' °C');
  diagnostic('设备提示',stale||!b.mode?'—':b.warnings?.join(' · ')||'无');
  diagnostic('左偏转向符号 / 输入时效',m.yaw_sign+' / '+(!b.mode||stale?'未知':b.input_fresh?'有效':'无新指令'));
  const transition=JSON.stringify(m.events);
  if(transition!==eventKey){
    eventKey=transition;
    $('events').replaceChildren(...m.events.map(ev=>{
      const item=document.createElement('li');
      const date=new Date(Date.now()-(s.t_mono_s-ev.at)*1000);
      item.appendChild(document.createElement('time')).textContent=date.toLocaleTimeString('zh-CN',{hour12:false});
      item.appendChild(document.createElement('b')).textContent=ev.state;
      item.appendChild(document.createElement('span')).textContent=ev.reason;
      return item;
    }));
  }
  const t=s.t_mono_s;
  if(t<historyData.at(-1)?.t) historyData=[];
  historyData.push({t,values:[values[0],values[1],values[5]]});
  while(historyData.length && historyData[0].t<t-10) historyData.shift();
  drawCharts();
  drawCamera();
  if(!m.demo && s.images.live!=null && imageMeta?.frame!==s.images.live) pullImage();
}

function drawCharts(){
  const end=historyData.at(-1)?.t;
  for(const {axis,value,canvas} of charts){
    const area=surface(canvas);
    if(!area)continue;
    const {g,width:w,height:h}=area, left=43, bottom=h-19, top=13;
    const range=Math.max(axis==='vtheta' ? .25 : .075,...historyData.flatMap(d=>d.values.map(v=>Math.abs(v?.[axis]||0))));
    const y=v=>top+(bottom-top)*(1-v/range)/2;
    value.textContent=fmt(historyData.at(-1)?.values[1]?.[axis]);
    g.font='11px system-ui';
    g.fillStyle='#a0b4c8';
    g.setLineDash([]);
    for(const n of [-1,0,1]){
      g.fillText((n*range).toFixed(3),1,y(n*range)+4);
      g.strokeStyle=n===0?'#42556a':'#253448';
      g.lineWidth=1;
      g.beginPath();g.moveTo(left,y(n*range));g.lineTo(w,y(n*range));g.stroke();
    }
    g.fillText('−10 s',left,h-2);g.fillText('现在',w-24,h-2);
    for(const k of [2,1,0]){
      g.beginPath();g.lineWidth=[1.5,2.1,3][k];g.setLineDash([[5,4],[],[]][k]);
      g.strokeStyle=['#ffc47c','#7abaff','#69e3bb'][k];
      let previous=null;
      for(const d of historyData){
        const v=d.values[k]?.[axis], x=w-(end-d.t)*(w-left)/10;
        if(!Number.isFinite(v)){previous=null;continue}
        if(previous===null||d.t-previous>.45) g.moveTo(x,y(v)); else g.lineTo(x,y(v));
        previous=d.t;
      }
      g.stroke();
    }
  }
}

function disconnect(){
  online=false;
  epoch++;
  image?.close();image=imageMeta=null;
  controls();
  show('conn','连接中断 · 重连中');show('phase','实时状态未知');show('elapsed','');
  show('reason','数据已停止更新，不能确认机器人是否停下');
  $('banner').style.setProperty('--status','var(--red)');
  show('label','画面中断');surface($('camera'));
  $('simulation').hidden=true;
  $('policy-status').hidden=true;
  for(const id of ['age','raw','pred','used','ready','active','mode','health','offset','frame'])show(id,'—');
  showDirections('',null,null,{offline:true});
  for(const cell of pipeline.flat())cell.textContent='—';
  for(const cell of cells.values())cell.textContent='—';
  historyData=[];drawCharts();
}
subscribe(render, disconnect, drawCharts);
