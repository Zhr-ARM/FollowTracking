'use strict';
if (document.body.hasAttribute('data-devices')) {
  const headers={'X-Follow-Request':'control'};
  const localView=document.querySelector('#local-dashboard .view');
  const home=localView.parentNode;
  const actions={launch:'正在启动视觉',end_preview:'正在关闭视觉',select:'等待模型回读',
    neutral:'正在进入默认姿态，等待板端确认',disarm:'正在卸力，等待板端确认',
    confirm_disarm:'正在确认卸力，不会使能',takeover:'正在接管速度控制',
    start:'等待启动确认',stop:'等待停止和站立确认',connect:'正在连接设备',rehearse:'正在连接模拟设备',
    refresh:'正在刷新',disconnect:'正在断开',forget:'正在断开'};
  let target=null, request='', pin='', busyImage=false, frameKey='', frameAt=0, choices='', draft='', version=0;
  let polling=false, reachable=true;
  $('devices').hidden=false;

  function error(text=''){
    show('d-error',text);
    $('d-error').hidden=!text;
  }
  function resetTrust(){
    pin='';
    $('d-trust').hidden=true;
  }
  function forgetImage(text){
    $('d-image').hidden=true;
    $('d-placeholder').hidden=false;
    show('d-camera-text',text);
    frameKey='';
    $('d-detection').hidden=$('d-recognition').hidden=true;
    const canvas=$('d-image');
    canvas.getContext('2d').clearRect(0,0,canvas.width,canvas.height);
  }
  function badge(id,text,tone){
    show(id,text);
    $(id).dataset.tone=tone;
  }
  function toggleAuth(open){
    $('d-auth').hidden=!open;
    $('d-settings').setAttribute('aria-expanded',String(open));

  }

  function layout(s){
    const linked=!!s?.token;
    $('d-form').hidden=$('d-intro').hidden=$('local-dashboard').hidden=linked;
    $('d-work').hidden=$('d-linked').hidden=$('d-stats').hidden=$('d-badge').hidden=!linked;
    if($('d-enable'))$('d-enable').hidden=!linked||!!s.simulated;
    $('conn').hidden=document.querySelector('nav .links').hidden=linked;
    if(linked){
      toggleAuth(false);
      $('d-password').value='';
      resetTrust();
    }
    const rehearsal=linked && s.simulated && s.controller && !s.stale;
    if(rehearsal && localView.parentNode===home) $('d-deck').prepend(localView);
    if(!rehearsal && localView.parentNode!==home) home.prepend(localView);
    $('d-camera').hidden=rehearsal;
  }

  function modelList(s){
    const gaits=s.gaits||[];
    const key=JSON.stringify([s.token,gaits]);
    const select=$('d-model');
    if(key!==choices){
      choices=key;
      select.replaceChildren(...gaits.map(g=>{
        const opt=new Option(policy(g.name)+(g.unavailable?' · '+g.unavailable:''),g.name);
        opt.disabled=!!g.unavailable;
        return opt;
      }));
      if(!gaits.length) select.add(new Option('等待设备模型列表',''));
    }
    if(draft===s.selected||gaits.length&&!gaits.some(g=>g.name===draft))draft='';
    const selection=draft||s.selected;
    if(selection&&gaits.some(g=>g.name===selection))select.value=selection;
    const gait=gaits.find(g=>g.name===select.value);
    const limits=gait?.limits;
    show('d-limits',limits?.vx?'vx '+limits.vx.join(' ~ ')+' m/s · vy '+limits.vy.join(' ~ ')+
      ' m/s · ω '+limits.vtheta.join(' ~ ')+' rad/s'+
      (Number.isFinite(gait.follow_max_vx)?' · 跟随前进上限 '+gait.follow_max_vx.toFixed(2)+' m/s':''):gait?.unavailable||'');
    const canChoose=reachable&&!s.stale && !request && !s.pending && !s.can_stop && gaits.length;
    select.disabled=!gaits.length;
    show('d-apply',s.pending==='select'||request==='select'?'确认中':s.reselect?'重新预选':
      gait&&s.selected===gait.name?'已预选':'预选模型');
    $('d-apply').disabled=!(canChoose && s.can_select && gait && !gait.unavailable && (s.reselect||s.selected!==gait.name));
    $('d-start').disabled=!(canChoose && s.can_start && gait && !gait.unavailable && s.selected===gait.name);
    show('d-selected',s.stale?'未知':(policy(s.selected)||'未预选')+(draft&&draft!==s.selected?' · 选择待提交':''));
    show('d-active',s.stale||!s.board?'未知':policy(s.board.active)||'未激活');
  }

  function explain(s){
    if(s.stale)return s.age_ms==null?'正在读取设备状态…':'设备状态已过期，无法确认是否停下。请在现场核对。';
    if(s.can_stop&&!s.controller)return '无法获取跟随状态，请在现场确认机器人是否已停止。';
    if(s.vision==='legacy')return '旧版正在实机跟随，缺少网页停止接口。请在原控制端停止，关闭本页不会停止跟随。';
    if(s.vision_error)return s.vision_error+'。暂时不能确认视觉服务状态。';
    if(s.vision==='off')return s.owned?'视觉进程正在初始化，请等待首帧。':
      s.simulated?'点击「启动视觉」载入模拟目标，然后选择行走模型。':'启动视觉后不会自动上力或行走。已运行的服务会自动接入。';
    if(!s.controller)return (s.legacy?'旧版视觉仅支持预览。':'当前为视觉预览。')+
      '可查看板端模型。要切换模型或启停跟随，设备需运行支持网页控制的跟随服务。';
    if(s.stopping)return '正在停止跟随，请等待运控回到站立待机。';
    if(draft&&s.running)return '已暂存下一次的选择，当前步态不变。停止跟随后请点「预选模型」提交。';
    if(s.running&&s.state==='LOST')return (s.reason||'目标丢失')+'。收到目标的下一次 KF 输出后恢复。';
    if(s.running)return s.state==='WAIT_TARGET'?'已启动，等待锁定。请单人举手向一侧挥动，收到 KF 输出后计算行走指令。':
      s.state==='WAIT_STATUS'?(s.reason||'正在等待新的板端状态')+'。保持跟随，状态和目标恢复后自动继续。':
      '跟随已启动。切换模型前请先停止跟随并等待回到站立待机。';
    if(s.board_error)return s.board_error+'。暂时无法确认步态。';
    if(s.state==='FAULT')return (s.reason||'跟随异常')+(s.can_close?'。已卸力，可关闭视觉后重新启动。':'。请先核对机身支撑和板端状态。');
    if(s.status_stale)return '跟随服务正在等待新的板端状态，已暂停启动。';
    if(s.pending==='select'||request==='select')return '等待板端确认预选，机器人不会因此行走。';
    if(s.board?.fault||!s.board?.healthy)return '板端异常 · '+(s.board?.fault||s.board?.health_blockers?.join('、')||'请核对设备状态');
    if(s.gait_error)return s.gait_error;
    if(s.can_takeover&&s.board?.velocity_owner==='external')
      return '外部正在发送非零速度。接管会清除待机速度，预留 30 秒给视觉跟随，不会自动行走。';
    if(s.board?.mode==='neutral'&&s.board?.upright===false)
      return '已使能。请先摆正机身，直立后才能启动跟随。';
    if(s.reselect)return '模型或速度范围有变化，请核对后点击「重新预选」。';
    if(!s.can_select&&!s.can_start)return s.start_blocker||'正在等待站立待机、步态就绪和控制权空闲。';
    if($('d-model').value!==s.selected)return '当前选择尚未确认，请点「预选模型」重试。';
    if(!s.can_start)return s.start_blocker|| (s.board?.mode==='disarmed'?'已卸力。先确认现场安全，再进入默认姿态。':
      '暂不可启动 · '+(s.board?.blockers?.join('、')||'请等待步态就绪和控制权空闲'));
    return s.valid?'模型和目标已就绪，点击「启动跟随」后将根据目标位置行走。':
      '模型已就绪，可先启动跟随再挥手。锁定有效目标前不会请求行走。';
  }

  const speedRows=[
    ['期望速度','desired'],['限速后','limited'],['归一化目标','normalized'],
    ['上次下发','sent'],['板端回读','requested'],['板端有效指令','effective'],['模型斜坡输入','ramped']
  ].map(([name,key])=>{
    const row=$('d-speeds').insertRow();
    if(!['desired','sent','effective'].includes(key))row.className='d-speed-detail';
    if(key==='effective')row.className='d-effective';
    row.insertCell().textContent=name+(['normalized','sent','requested'].includes(key)?' ¹':'');
    return [key,['vx','vy','vtheta'].map(()=>row.insertCell())];
  });
  $('d-expand').onclick=()=>{
    const open=$('d-velocity').classList.toggle('all-stages');
    $('d-expand').setAttribute('aria-expanded',String(open));
    show('d-expand',open?'收起阶段':'展开全部阶段');
  };
  function visualInput(s) {
    const offline=s.stale||!reachable||s.online===false;
    const latest=offline?null:s.vision_input;
    const usingControl=!!(s.controller && s.running && !s.stopping && !s.motion_exited);
    const sig=usingControl && !offline ? s.signals : null;
    // While following, never substitute the newest preview for the frame used by the controller.
    const valid=!!latest && (usingControl?sig?.target_valid===true:latest.valid===true);
    const frame=usingControl?sig?.frame:latest?.frame;
    const age=usingControl?sig?.age_ms:latest?.age_ms;
    const state=usingControl?sig?.target_state:latest?.state;
    const raw=valid?(usingControl?sig.raw:latest.raw_height):null;
    const pred=valid?(usingControl?sig.predicted:latest.height_ratio):null;
    const used=valid?(usingControl?sig.height:pred):null;
    const err=valid?(usingControl?sig.error:latest.ex_left):null;
    const vx=valid?(usingControl?sig.vx_px_s:latest.vx_px_s):null;
    const rate=valid&&usingControl?sig.rate:null;
    const signed=(v,n)=>Number.isFinite(v)?(v>0?'+':'')+v.toFixed(n):'—';
    function marker(id,fraction){
      const dot=$(id).querySelector('i');
      dot.hidden=!Number.isFinite(fraction);
      if(!dot.hidden)dot.style.left=Math.max(0,Math.min(100,100*fraction))+'%';
    }
    const waiting=usingControl&&s.state==='WAIT_STATUS';
    const tag=offline?'状态过期':!latest?'等待视觉':waiting?'等待板端':
      valid?(state==='coasting'?'KF 预测':'输入有效'):state==='lost'?'目标丢失':'等待有效目标';
    show('d-input-state',tag);
    $('d-input-state').dataset.tone=valid&&!waiting?'ok':latest?'warn':'off';
    show('d-input-source',offline||!latest?'':usingControl?'本次速度决策所用数据':'视觉预览 · 未用于跟随');
    show('d-input-frame',frame==null?'—':'#'+frame+' · '+ms(age));
    show('d-input-latest',latest?.frame==null?'等待图像':'最新视觉 #'+latest.frame+' · '+(latest.valid?'KF':latest.state==='lost'?'目标丢失':'等待目标'));
    show('d-input-error',!Number.isFinite(err)?'—':(err>0?'偏左 ':err<0?'偏右 ':'居中 ')+signed(err,3));
    marker('d-error-track',Number.isFinite(err)?(1-err)/2:null);
    show('d-input-vx',!Number.isFinite(vx)?'—':(vx>0?'向右 ':vx<0?'向左 ':'')+signed(vx,1));
    show('d-input-rate','偏差变化率 '+(Number.isFinite(rate)?signed(rate,3)+' /s':'—'));
    show('d-height-label',(usingControl?'采用框高':'预测框高')+' · 停止线 60%');
    show('d-input-height',pct(used));
    marker('d-height-track',used);
    show('d-input-boxes',(state==='coasting'?'上次实测框高 ':'原始框高 ')+pct(raw)+' · 预测框高 '+pct(pred));
    const decision=(phases[s.state]||'跟随控制')+(s.reason?' · '+s.reason:'');
    show('d-input-action',offline?'设备状态已过期':s.motion_exited?'控制已退出 · '+(s.reason||'请检查运控状态'):
      !latest?'等待视觉服务':usingControl||s.stopping?decision:'启动跟随后，这里会显示控制器采用的帧和判断原因。');
  }

  let gainsKey='';
  function renderModelGains(rows){
    const section=$('d-gains');
    section.hidden=!rows?.length;
    const key=JSON.stringify(rows||[]);
    if(key===gainsKey)return;
    gainsKey=key;
    const body=$('d-gain-rows');
    body.replaceChildren();
    if(section.hidden){section.open=false;return;}
    let matches=0, pending=0;
    for(const [joint,p,d,liveP,liveD] of rows){
      const fresh=Number.isFinite(liveP)&&Number.isFinite(liveD);
      const match=fresh&&p===liveP&&d===liveD;
      if(!fresh)pending++;
      if(match)matches++;
      const row=body.insertRow();
      row.insertCell().textContent=joint;
      row.insertCell().textContent=p+' / '+d;
      const cell=row.insertCell();
      cell.textContent=fresh?liveP+' / '+liveD:'等待上报';
      cell.style.color=match?'var(--mint)':fresh?'var(--amber)':'var(--dim)';
    }
    const mismatch=rows.length-matches-pending;
    show('d-gain-status','模型 Kp / Kd · '+(mismatch?mismatch+' 个关节与 MCU 上报不同':
      pending?'等待 MCU 上报 '+pending+' 个关节':matches+' 个关节与 MCU 上报一致'));
    $('d-gain-status').style.color=mismatch?'var(--amber)':pending?'var(--dim)':'var(--mint)';
  }

  function speeds(s){
    visualInput(s);
    const sig=s.signals||{}, board=s.board||{};
    const data={...sig,requested:board.requested,effective:board.effective};
    const offline=s.stale||!reachable||s.online===false;
    // An independent controller can drive the robot with vision off.
    // Show its request only while the board reports a fresh external input.
    const external=!offline&&!s.simulated&&!s.running&&!s.stopping&&board.velocity_owner==='external';
    const intent=external?(board.input_fresh===true?board.requested:null):sig.desired;
    if($('d-intent-source'))show('d-intent-source',external?'期望动作 · 外部输入':
      !offline&&s.controller?'期望动作 · 视觉跟随':'期望动作');
    showDirections('d-',intent,board.effective,{
      offline, running:external?undefined:s.controller?s.running:s.vision==='off'?false:undefined,
      stopping:s.stopping, motion_exited:!external&&s.motion_exited
    });
    renderModelGains(offline?null:board.model_gains);
    const hint=$('d-gain-hint');
    if(hint){
      hint.hidden=offline||!!s.simulated||!board.mode||!!board.model_gains?.length;
      if(!hint.hidden)show('d-gain-hint',board.mode==='walk'?
        '模型 Kp / Kd · 暂无板端上报':'模型 Kp / Kd · 启动步态后显示');
    }
    for(const [key,cells] of speedRows){
      const v=offline?null:data[key];
      cells.forEach((cell,i)=>{
        const value=Array.isArray(v)?v[i]:v?.[['vx','vy','vtheta'][i]];
        cell.textContent=Number.isFinite(value)?value.toFixed(4):'—';
      });
    }
    show('d-speed-info',offline?'状态过期':external?
      (board.input_fresh===true?'期望动作来自板端回读的外部指令':'外部输入已失效'):
      !s.controller?'跟随未接入':!sig.sent?'未下发':
      '下发确认距采样 '+ms(sig.sent_age_ms)+' · '+(board.input_fresh==null?'输入状态未知':board.input_fresh?'板端输入有效':'板端输入已失效'));
    const direction=offline||!s.controller?'':s.yaw_sign===1?' 当前画面左偏发正转向。':
      s.yaw_sign===-1?' 当前画面左偏发负转向，请核对镜像设置。':' 尚未回读转向配置。';
    show('d-speed-meta','¹ 归一化指令 −1 到 1。其余为 m/s 和 rad/s，左转为正。'+direction+
      (sig.frame&&!offline?' 控制帧 #'+sig.frame+' · 帧龄 '+ms(sig.age_ms):''));
    if(!$('d-sampling'))return;
    const t=s.timing, last=s.last_timeout;
    $('d-sampling').hidden=offline||!t;
    if(!offline&&t)show('d-sampling','无新观测 '+ms(t.silence_ms)+' / '+ms(t.loss_ms)+' · 图像帧龄 '+ms(t.age_ms)+
      ' · 观测间隔 '+ms(t.gap_ms)+' · 处理耗时 '+ms(t.processing_ms)+
      (s.controller?' · 运控状态年龄 '+ms(sig.status_age_ms)+' / '+ms(t.status_limit_ms):''));
    $('d-last-timeout').hidden=!last||!!s.current_timeout;
    if(last)show('d-last-timeout','最近一次采到超时 · '+last.seconds_ago+' 秒前 · '+last.reason+
      (last.frame!=null?' · #'+last.frame:'')+(last.timing?' · 当时视觉帧龄 '+ms(last.timing.age_ms):'')+
      (last.status_age_ms!=null?' · 运控状态年龄 '+ms(last.status_age_ms):''));
  }

  function renderPerformance(s){
    if(!$('d-performance'))return;
    const offline=!reachable||s.stale||!s.board;
    const data=offline?{}:s.performance||{}, rt=data.runtime, tick=rt?.tick;
    const put=(id,value)=>show('d-perf-'+id,value);
    const num=n=>Number.isFinite(n)?String(n):'—';
    const dur=n=>Number.isFinite(n)?n.toFixed(2)+' ms':'—';
    const pair=(a,b)=>dur(a)+' / '+dur(b);
    const latest=data.follow_cycle, gap=data.follow_gap;
    put('summary',offline?'等待设备状态':s.simulated?'模拟演练 · 无实机数据':
        rt?'发包 '+num(rt.tx_hz)+' Hz · 最大间隔 '+dur(rt.tx_max_ms):'基础数据 · 未接入板端分段计时');
    put('cycle',pair(latest?.last,latest?.p95));
    put('command',pair(gap?.last,gap?.maximum));
    put('rtt',pair(offline?null:s.board.rtt_ms,data.vision_rtt_ms));
    put('feedback',dur(data.feedback_age_ms));
    put('hz',Number.isFinite(rt?.tx_hz)?num(rt.tx_hz)+' Hz':'—');
    put('tx',pair(rt?.tx_gap_ms,rt?.tx_max_ms));
    put('send',dur(rt?.send_ms??data.send_ms));
    put('rx',pair(rt?.rx_gap_ms,rt?.rx_max_ms));
    $('d-performance').classList.toggle('is-demo',!!s.simulated);
    put('infer',s.simulated?(data.demo_steps?'ONNX '+dur(data.demo_ms):data.demo_steps===0?'姿态过渡中':'—'):
        pair(data.policy_ms,tick?.infer_ms));
    put('demo-steps',num(data.demo_steps));
    put('cpu',pair(tick?.wall_ms,tick?.cpu_ms));
    put('lock',pair(tick?.entry_lock_ms,tick?.commit_lock_ms));
    put('sched',rt&&tick?.run_delay_ms==null?'未采集':dur(tick?.run_delay_ms));
    put('faults',num(tick?.minor_faults)+' / '+num(tick?.major_faults));
    put('watchdogs',num(rt?.watchdog_events));
    const last=rt?.last_gap, slow=rt?.last_slow_tick;
    const warnings=[];
    if(last)warnings.push('最近发包延迟 #'+num(last.sequence)+' · 间隔 '+dur(last.gap_ms)+
      ' · 发送耗时 '+dur(last.send_ms)+' · 反馈年龄 '+dur(last.feedback_age_ms));
    if(slow)warnings.push('最近慢周期 · 周期间等待 '+dur(slow.between_ticks_ms)+' · 执行 '+dur(slow.wall_ms)+
      ' · CPU '+dur(slow.cpu_ms)+' · 推理 '+dur(slow.infer_ms)+
      ' · 入口 / 提交等锁 '+pair(slow.entry_lock_ms,slow.commit_lock_ms)+
      ' · 调度排队 '+dur(slow.run_delay_ms)+' · 主缺页 '+num(slow.major_faults));
    put('spike',warnings.join('。'));
    const names=Array.isArray(data.fault_names)?data.fault_names:[];
    put('history',!data.fault_count?'':'MCU 累计故障 '+num(data.fault_count)+' · 最近锁存 #'+num(data.fault_seq)+
        ' · '+(names.includes('host_watchdog')?'主机看门狗，故障时指令年龄 '+dur(Number.isFinite(data.host_age_us)?data.host_age_us/1000:null):names.join(' / '))+
        '。锁存记录仅供回看。');
    put('source',offline?'状态不可用，已隐藏上次读数。':s.simulated?'跟随数据来自模拟会话，推理为本机 ONNX 测量。':
      rt?'发包频率取最近 50 个间隔，关节指令与反馈最大值自运控进程启动累计。间隔达到 '+num(rt.report_ms)+
        ' ms 只记日志。新增看门狗从首份 MCU 诊断后开始统计。':
        '当前运控版本只提供基础数据。面板中的横线表示尚无采样，不能据此判定没有延迟。');
  }

  function renderOwnership(s){
    const b=s.board;
    const owner=b?.velocity_owner;
    const box=$('d-ownership'), button=$('d-takeover');
    const available=reachable&&!s.stale&&!!b;
    box.hidden=!!s.simulated||!owner;
    if(box.hidden)return;
    box.dataset.owner=available?owner:'';
    const seconds=Math.ceil(Number(b.reserve_s)||0);
    const labels={idle:'空闲',idle_zero:'空闲 · 收到外部零速',external:'外部速度输入',
      reserved:'已预留给跟随 · '+seconds+' 秒',follow:'视觉跟随'};
    show('d-owner',!available?'状态已过期':b.mode==='disarmed'?'已卸力':
      s.running&&b.mode==='neutral'&&owner!=='reserved'?'等待目标，尚未行走':labels[owner]||'待确认');
    button.disabled=!available||!!request||!!s.pending||!s.can_takeover;
    button.title='仅在默认姿态下预留速度控制 30 秒，不使能，不启动跟随。';
    show('d-takeover',owner==='reserved'||owner==='follow'?'已接管':request==='takeover'||s.pending==='takeover'?'接管中':'接管控制权');
  }

  function renderPower(s){
    renderOwnership(s);
    const b=s.board;
    const ready=reachable&&!s.stale&&!s.pending&&s.can_neutral===true;
    const record=reachable&&!s.stale&&!s.pending&&!!s.confirm_disarm_id;
    const pending=request||s.pending;
    const state=!reachable?'控制台失联，等待重连':s.stale?'状态过期，等待新数据':
      pending?actions[pending]||'正在读取状态':
      ready?(b?.upright===false?'机身未直立，仍可使能。':'')+'使能会立即上力，机身与夹爪可能运动。请先稳固支撑并清空周围区域。':
      s.neutral_reason||s.neutral_blocker||'等待实机状态';
    if($('d-enable')){
      const hint=s.neutral_reason===undefined?' · 控制台后端尚未加载新版使能检查':
        record&&!request?'。排查停机原因后，可单独确认卸力。':'';
      const prior=reachable&&!s.stale&&!pending&&b?.previous_stop==='Calibration heartbeat expired'
        ?'上次校准因心跳超时退出，已卸力。':'';
      show('d-enable-reason',prior+state+hint);
      $('d-enable').dataset.tone=!reachable||s.stale||b?.fault?'bad':b?.upright===false?'warn':
        ready||b?.mode==='neutral'&&b.enabled&&b.healthy?'ok':'warn';
      $('d-confirm-disarm').hidden=!record;
      $('d-confirm-disarm').disabled=!!request;
    }
    $('d-neutral').hidden=$('d-disarm').hidden=!!s.simulated;
    $('d-neutral').disabled=!!request||!ready;
    $('d-neutral').title=ready?'立即请求 '+s.ip+' 上力，进入默认姿态，不启动跟随':state;
    $('d-disarm').disabled=!reachable||request==='disarm'||(!s.can_disarm&&request!=='neutral');
  }

  function renderDevice(){
    const s=target;
    const connecting=request==='connect'||request==='rehearse';
    for(const id of ['d-connect','d-demo','d-settings','d-ip','d-user','d-password','d-accept','d-cancel']){
      $(id).disabled=!!request || !reachable;
    }
    show('d-connect',connecting?'正在连接…':'连接设备');
    layout(s);
    if(!s?.token)return;
    const b=s.board, sim=s.simulated, stale=s.stale;
    show('d-badge',sim?'本机演练 · 模拟数据':'实机连接 · '+s.ip);
    $('d-badge').style.color=sim?'var(--blue)':'var(--amber)';
    show('d-target',sim?'5070ti · 模拟设备':s.ip);
    renderPower(s);
    const issue=!reachable?'控制台连接中断，等待重连。':!s.online&&s.age_ms!=null?'SSH 已断开，请核对设备状态并重新连接。':
      stale&&s.age_ms!=null?'状态回读已过期，等待重新连接。':s.current_timeout||s.gait_error||'';
    $('d-incident').hidden=!issue;
    show('d-incident',issue);
    show('d-age',s.age_ms==null?'读取中':stale?'状态未知':'更新于 '+(s.age_ms/1000).toFixed(1)+' 秒前');
    show('d-link-label',sim?'本机连接':'SSH 连接');
    badge('d-ssh',!reachable?'控制台失联':s.age_ms==null?'检查中':!s.online?'连接中断':stale?'状态超时':'已连接',
      !stale?'ok':s.age_ms==null?'warn':'bad');
    show('d-network',sim?'内存模拟 · 无网络请求':!stale&&b?'运控往返 '+ms(b.rtt_ms):'5070ti → 机器人');
    badge('d-runtime',stale?'未知':b?(b.enabled?'已使能':'未使能')+' · '+b.mode:'未连接',stale||!b||b.fault?'bad':b.healthy?'ok':'warn');
    show('d-power',stale?'等待回读':b?[b.battery==null?'':b.battery+' V',b.temperature==null?'':b.temperature+' °C',
      b.voltage_issue,...(b.warnings||[]),
      !b.healthy?'运控异常':b.fault?'有停机记录':b.previous_stop?'上次校准超时':b.ready?'步态就绪':'步态未就绪'].filter(Boolean).join(' · '):s.board_error);
    const visionLabel={off:s.owned?'启动中':'未启动',preview:'仅预览',live:sim?'模拟视觉':'运行中',legacy:'旧版运行中',unknown:'无法读取'};
    badge('d-vision',stale?'未知':visionLabel[s.vision]||'检测中',stale||s.vision==='unknown'?'bad':s.vision==='off'?'':'ok');
    show('d-frame',!stale&&s.frame!=null?'帧 #'+s.frame+(s.valid?' · 已锁定目标':' · 等待目标'):s.vision_error||'等待图像');
    badge('d-phase',stale?'未知':s.stopping?'停止中':phases[s.state]||
      (s.vision==='legacy'?'旧版实机服务':s.controller?s.state:'未接入'),stale||s.state==='FAULT'?'bad':s.running?'ok':'');
    show('d-reason',stale?'等待确认':s.reason||(s.controller?'跟随服务已接入':s.vision==='preview'?'仅接收画面':'等待跟随服务'));
    show('d-source',sim?'模拟设备':s.ip);
    if(stale || !['preview','live','legacy'].includes(s.vision)){
      forgetImage(stale?'等待设备状态':s.vision==='off'?'启动视觉后在这里查看画面':'等待视觉状态');
    }else if(!frameKey)show('d-camera-text','等待相机画面');
    const boardLink=$('d-board-link');
    boardLink.hidden=!!(sim||stale||!s.controller||!b||b.mode!=='disarmed');
    if(!boardLink.hidden)boardLink.href='http://'+s.ip+':1024/';
    modelList(s);
    speeds(s);
    renderPerformance(s);
    show('d-why',explain(s));
    $('d-refresh').disabled=!!request||!reachable;
    const forced=s.can_forget&&!s.can_disconnect;
    $('d-disconnect').disabled=!!request||!reachable||(!s.can_disconnect&&!forced);
    show('d-disconnect',forced?'移除失联设备':'断开连接');
    $('d-disconnect').title=$('d-disconnect').disabled?'请先停止跟随并关闭本次启动的视觉':'';
    show('d-launch',s.owned?'关闭视觉':s.vision==='off'||s.vision==='unknown'||stale?'启动视觉':'视觉已接入');
    $('d-launch').disabled=!!request || !(s.can_launch||s.can_close);
    $('d-stop').disabled=(!s.can_stop && request!=='start') || request==='stop';
    const pending=request||s.pending;
    const note=actions[pending]||s.note||'';
    show('d-note',note);
    $('d-note').hidden=!note||note===$('d-error').textContent;
    $('d-note').className=pending?'pending':s.note?.includes('未确认')||s.note?.includes('失败')?'unknown':'';
    show('d-warning',sim?'本机演练使用模拟目标和模拟运控。夹爪模型在 5070ti 上执行 ONNX 推理。':
      '关闭网页不会停止实机跟随。停止跟随会请求零速并尝试回到站立，电机仍可能使能。');
  }

  async function refresh(){
    if(polling)return;
    polling=true;
    const rev=version;
    try{
      const r=await fetch('/device/status',{headers,cache:'no-store',signal:AbortSignal.timeout(2500)});
      if(!r.ok)throw Error();
      const data=await r.json();
      if(rev!==version)return;
      if(data.token!==target?.token){
        forgetImage('');
        choices=draft='';
        if(target?.token)error('连接已变化，已刷新设备状态');
      }
      if(!reachable)error();
      reachable=true;
      target=data;
      renderDevice();
    }catch{
      if(rev!==version)return;
      reachable=false;
      if(target?.token)target={...target,stale:true,can_launch:false,can_close:false,can_select:false};
      error('5070ti 控制台连接中断，正在重试。无法确认设备是否停下。');
      renderDevice();
    }finally{
      polling=false;
    }
  }

  async function act(action,extra={}){
    if(request&&!['stop','disarm'].includes(action))return;
    const rev=++version;
    request=action;
    error();
    renderDevice();
    const data={action,...extra};
    if(target?.token)data.token=target.token;
    try{
      const r=await fetch('/device/control',{method:'POST',headers:{...headers,'Content-Type':'application/json'},
        body:JSON.stringify(data),signal:AbortSignal.timeout(action==='connect'?20000:8000)});
      const result=await r.json();
      if(rev!==version)return;
      if(result.fingerprint){
        pin=result.fingerprint;
        show('d-host','首次连接 · '+data.ip);
        show('d-key',pin);
        $('d-trust').hidden=false;
      }else{
        resetTrust();
        $('d-password').value='';
        if(!r.ok)throw Error(result.message||'操作未确认');
        if(action==='disconnect'||action==='forget'){
          target=null;
          forgetImage('');
        }
      }
    }catch(e){
      if(rev===version){
        $('d-password').value='';
        error(e.name==='TimeoutError'?'控制台请求超时 · '+(actions[action]||'操作')+'结果未知，请核对设备状态':e.message);
      }
    }finally{
      if(rev===version){
        await refresh();
        request='';
        renderDevice();
      }
    }
  }
  function connect(fingerprint=''){
    const ip=$('d-ip').value.trim();
    if(!/^\d{1,3}(\.\d{1,3}){3}$/.test(ip))return error('请输入机器人 IPv4 地址');
    if(!$('d-password').value)return error('请输入本次连接的 SSH 密码');
    act('connect',{ip,username:$('d-user').value.trim(),password:$('d-password').value,fingerprint});
  }
  $('d-form').onsubmit=e=>{e.preventDefault();connect()};
  $('d-settings').onclick=()=>toggleAuth($('d-auth').hidden);
  $('d-demo').onclick=()=>act('rehearse');
  for(const id of ['d-ip','d-user'])$(id).oninput=()=>{
    resetTrust();
    $('d-password').value='';
  };
  $('d-accept').onclick=()=>{if(pin)connect(pin)};
  $('d-cancel').onclick=()=>{resetTrust();$('d-password').value=''};
  $('d-refresh').onclick=()=>act('refresh');
  $('d-disconnect').onclick=()=>{
    if(target.can_disconnect)act('disconnect');
    else if(confirm('无法确认机器人是否停止。移除连接不会停止跟随。已在现场确认设备安全并移除？'))act('forget');
  };
  $('d-launch').onclick=()=>act(target.owned?'end_preview':'launch');
  $('d-model').onchange=()=>{
    draft=$('d-model').value;
    modelList(target);
    show('d-why',explain(target));
    if(!$('d-apply').disabled)act('select',{value:$('d-model').value});
  };
  $('d-apply').onclick=()=>act('select',{value:$('d-model').value});
  $('d-takeover').onclick=()=>{
    const s=target;
    if(!s?.can_takeover||!s.token||s.simulated||!reachable||s.stale||s.pending||request)return;
    act('takeover',{value:s.ip});
  };
  $('d-start').onclick=()=>{
    const value=$('d-model').value;
    if(target.simulated||confirm('确认让 '+target.ip+' 使用「'+policy(value)+'」跟随目标？机器人可能行走，请确保现场可随时停止。')){
      act('start',{value});
    }
  };
  $('d-stop').onclick=()=>act('stop');
  $('d-neutral').onclick=()=>{
    const s=target;
    if(!s?.token||s.simulated||!reachable||request||s.stale||s.pending||!s.can_neutral)return;
    act('neutral',{value:s.ip});
  };
  $('d-confirm-disarm')?.addEventListener('click',()=>{
    const s=target;
    if(!s?.confirm_disarm_id||s.simulated||s.stale||s.pending||!reachable||request)return;
    if(confirm(s.ip+' 已报告卸力。上次停机记录为 '+s.board.fault+'。请确认已排查故障并稳固支撑机身。再次发送卸力会清除当前停机提示，不会上力或启动跟随。确认继续？'))
      act('confirm_disarm',{value:s.confirm_disarm_id});
  });
  $('d-disarm').onclick=()=>{
    const s=target;
    if(!s?.token||s.simulated)return;
    if(confirm('确认让 '+s.ip+' 卸力？电机会失去支撑力矩，机器人可能倒下。请先稳固支撑机身。'))
      act('disarm',{value:s.ip});
  };

  function drawRecognition(bitmap,m){
    const canvas=$('d-image');
    const w=bitmap.width,h=bitmap.height;
    if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h}
    const ctx=canvas.getContext('2d');
    ctx.drawImage(bitmap,0,0);
    const [sw,sh]=Array.isArray(m.size)&&m.size.length===2?m.size:[w,h];
    const validBox=b=>Array.isArray(b)&&b.length===4&&b.every(Number.isFinite)&&b[2]>b[0]&&b[3]>b[1];
    const candidates=Array.isArray(m.boxes)?m.boxes.filter(b=>Array.isArray(b)&&validBox(b.slice(1,5))):[];
    const tracked=m.status==='tracking'&&(validBox(m.box)||validBox(m.raw_box));
    const preview=[m.preview_box,m.raw_box,m.box].find(validBox);
    const weak=!tracked&&!!preview;
    const lost=m.status==='lost';
    const waving=m.phase==='pose';
    const count=candidates.length;
    function outline(box,color,label='',dashed=false){
      if(!validBox(box)||!(sw>0&&sh>0))return;
      const [l,t,r,b]=box;
      const x=Math.max(1,l*w/sw),y=Math.max(1,t*h/sh);
      const bw=Math.min(w-1,r*w/sw)-x,bh=Math.min(h-1,b*h/sh)-y;
      if(bw<1||bh<1)return;
      ctx.save();
      ctx.lineWidth=dashed?2:3;
      ctx.strokeStyle=color;
      ctx.setLineDash(dashed?[7,5]:[]);
      ctx.strokeRect(x,y,bw,bh);
      if(label){
        const font=Math.max(14,Math.round(Math.max(w,h)*.028));
        ctx.font='600 '+font+'px system-ui';
        const tw=ctx.measureText(label).width+14,th=font+10;
        const tx=Math.min(x,w-tw),ty=y>th?y-th:y;
        ctx.fillStyle=color;ctx.fillRect(tx,ty,tw,th);
        ctx.fillStyle='#06131e';ctx.fillText(label,tx+7,ty+font+1);
      }
      ctx.restore();
    }
    if(tracked){
      outline(m.raw_box,'#7abaff','',true);
      outline(validBox(m.box)?m.box:m.raw_box,'#69e3bb','ID 1'+(Number.isFinite(m.score)?' · '+m.score.toFixed(2):''));
    }else if(weak){
      outline(preview,'#7abaff','仅预览'+(Number.isFinite(m.score)?' · '+m.score.toFixed(2):''),true);
    }else candidates.forEach((box,i)=>{
      const score=Number.isFinite(box[5])?' · '+Math.round(box[5]*100)+'%':'';
      outline(box.slice(1,5),'#ffc47c','候选 '+(i+1)+score);
    });
    const bridge=tracked&&m.source==='kf';
    const label=bridge?'KF 预测':tracked?'跟踪中 · ID 1':weak?'跟踪框 · 仅预览':lost?'目标丢失':count?'识别到 '+count+' 人':'未识别到人';
    const action=tracked?'已锁定目标':weak?'等待重新确认':lost?'正在寻找原目标':m.event==='wave-ambiguous'?'多人挥手，请单人重试':
      waving?(count?'等待挥手选人':'正在识别人形'):'正在检测目标';
    let detail='帧 #'+(m.frame??'—');
    if((tracked||weak) && Number.isFinite(m.score))detail+=' · 跟踪分数 '+m.score.toFixed(3);
    if(tracked||weak){
      if(Number.isFinite(m.track_threshold))detail+=' · 门槛 '+m.track_threshold.toFixed(2);
    }else if(Number.isFinite(m.detection_threshold))detail+=' · '+(waving?'姿态':'人体')+'检测门槛 '+Math.round(m.detection_threshold*100)+'%';
    const required=m.wave_required||1;
    if(waving&&count)detail+=' · 挥手行程 '+Math.min(m.wave_swings||0,required)+'/'+required;
    if(count&&!tracked)detail+=' · 检测帧';
    show('d-detection',label);
    $('d-detection').dataset.state=tracked?'tracking':lost?'lost':'waiting';
    show('d-rec-state',action);
    show('d-rec-detail',detail);
    show('d-rec-hint',bridge?'当前帧未获得可靠原始框，绿色框由最近的真实观测预测。':tracked?'绿色框为锁定位置，蓝色虚线为跟踪原始框。':
      weak?'蓝色虚线表示跟踪器仍能给出位置，此框仅供预览，不参与行走控制。':
      lost?'原目标暂时离开画面，跟随控制器将请求零速并等待重新识别。':
      waving&&m.event==='wave-ambiguous'?'检测到多人同时挥手，请由一人重新挥手。':
      waving&&required===2?(m.wave_gap_reset?'姿态采样中断，已重新计数。':!m.wave_points?'请露出双肩，手腕举过肩和肘。':
        m.wave_swings===1?'反向挥回来。':'保持手腕举起。')+'左右往返一次，每段至少 '+Math.round(100*(m.wave_span||.25))+'% 肩宽。':
      waving&&required===1?(m.wave_gap_reset?'姿态采样中断，已重新计数。':'')+
        '露出双肩，将一只手举过肩和肘，向左或向右横移至少 '+Math.round(100*(m.wave_span||.25))+'% 肩宽。':
      waving?'面向相机，露出双肩。将一只手举过肩膀，连续左右挥动，直到出现绿色 ID 1 框。':
      '等待相机检测到有效目标。');
    $('d-detection').hidden=$('d-recognition').hidden=$('d-image').hidden=false;
    $('d-placeholder').hidden=true;
  }

  async function camera(){
    const s=target;
    if(busyImage||!s?.token||s.simulated||s.stale||document.hidden||!['live','preview','legacy'].includes(s.vision))return;
    busyImage=true;
    let bitmap;
    try{
      const r=await fetch('/device/live.jpg',{headers:{...headers,'X-Device-Token':s.token},
        cache:'no-store',signal:AbortSignal.timeout(3200)});
      if(!r.ok)throw Error();
      const m=JSON.parse(r.headers.get('X-Tracking')||'{}');
      bitmap=await createImageBitmap(await r.blob());
      if(target?.token!==s.token||target.stale||target.vision!==s.vision)return;
      const key=s.token+'/'+(m.source||'live')+'/'+m.frame;
      if(m.frame!=null && key===frameKey && performance.now()-frameAt>1800){
        $('d-image').hidden=$('d-detection').hidden=$('d-recognition').hidden=true;
        $('d-placeholder').hidden=false;
        show('d-camera-text','相机帧未更新，等待恢复');
        return;
      }
      if(key!==frameKey){frameKey=key;frameAt=performance.now()}
      drawRecognition(bitmap,m);
    }catch{
      if(target?.token===s.token)forgetImage('相机画面暂不可用');
    }finally{bitmap?.close();busyImage=false}
  }
  refresh();
  setInterval(()=>{if(!request)refresh()},350);
  setInterval(camera,230);
}
