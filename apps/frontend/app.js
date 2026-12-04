'use strict';
const $ = (id) => document.getElementById(id);
let STORE = 'highlight.studio.workspace.v2';
const EXECUTION_STORE='highlight.studio.execution.v1';
let execution='cloud';
try{const saved=localStorage.getItem(EXECUTION_STORE);if(['cloud','local','debug'].includes(saved))execution=saved;}catch{}
const ACTIVE = new Set(['queued', 'running']);
const names = {queued:'排队等待',running:'正在分析',succeeded:'分析完成',failed:'分析失败',cancelled:'已取消'};
const state = {sample:null,archiveActive:false,historyId:null,metadataOnly:false,downloadUrl:null,file:null, url:null, ratio:[9,16], model:null, ready:false, task:null, plan:null, record:null, exporting:null, autoDownloadId:null, dirty:false, busy:false, epoch:0, crop:false, cropMap:new Map(), previewSegment:null, previewEnded:false, records:[], pending:null};
let taskTimer, exportTimer, playbackAnimation, timelinePointerId=null;
const localHost = ['127.0.0.1','localhost','[::1]'].includes(location.hostname);
let deployment = {location:'local'};
let serviceInfo={remote:null,demo:null},serviceTimer,checkingService=false;
let sampleInfo=null;
let remoteSettings=null,configSaving=false,configNotice='',configNoticeError=false;
const remoteService = () => deployment.location === 'remote';
const localDemo = () => deployment.local_demo===true&&execution==='debug';
const cloudReady = () => deployment.local_demo===true?!!serviceInfo.remote?.ready:remoteService()&&state.ready;
function servicePath(path,backend=null){
  if(path.startsWith('/api/v1/history')||path.startsWith('/api/v1/demo-sample')||['/api/v1/deployment','/api/v1/remote-config'].includes(path))return path;
  if(state.historyId&&backend===null&&/^\/api\/v1\/(tasks|exports)/.test(path))return `/history/${state.historyId}${path}`;
  if(state.sample&&backend===null&&/^\/api\/v1\/(tasks|exports)/.test(path))return '/sample'+path;
  if(deployment.local_demo!==true)return path;
  if(backend==='demo'||backend===null&&localDemo())return '/demo'+path;
  const target=backend==='remote'?deployment.server_id:state.record?.serverId||state.pending?.serverId||deployment.server_id;
  return target?`/remote/${target}${path}`:path;
}
function recordAvailable(record){return !record||record.execution==='debug'||!record.serverId||!deployment.server_id||record.serverId===deployment.server_id;}
function useActiveService(){if(deployment.local_demo===true){const info=localDemo()?serviceInfo.demo:serviceInfo.remote;state.model=info?.model||null;state.ready=!!info?.ready;}}
function renderService(){
  useActiveService();const model=state.model;
  if(state.archiveActive){$('service-dot').className='status-dot online';$('service-label').textContent='本机历史记录';$('mode-notice').textContent=state.task?.mock?'演示记录：未进行真实内容分析。':'';$('mode-explanation').textContent='查看已保存结果无需连接预测服务器。';$('settings-ready').textContent='本机记录可用';return;}
  if(state.sample){$('service-dot').className='status-dot online';$('service-label').textContent='示例视频演示';$('mode-notice').textContent='预设示例：仅演示操作流程，不调用 AI 模型。';$('mode-explanation').textContent='点击预测后约 10 秒展示预设高光，可继续调整、预览和导出。';$('settings-engine').textContent='预设演示';$('settings-mode').textContent='本机示例';$('settings-ready').textContent='示例可以使用';return;}
  $('service-dot').className=`status-dot ${state.ready?'online':'offline'}`;
  $('service-label').textContent=state.ready?(localDemo()?'本机测试已就绪':'服务已连接'):'服务暂不可用';
  $('mode-notice').textContent=model?.mock?'演示模式：仅供体验操作流程，不进行真实内容分析。':'';
  $('mode-explanation').textContent=model?.mock?'演示模式可以体验导入、任务与编辑操作；不会调用 AI 分析视频内容。':'自动发现高光，支持片段调整、裁剪预览与成片下载。';
  $('settings-engine').textContent=model?.mock?'演示分析':'智能分析';
  $('settings-mode').textContent=localDemo()?'本机演示':model?.mock?'演示':remoteService()?'云端处理':'本机处理';
  $('settings-ready').textContent=state.ready?'可以使用':'暂不可用';
}
const canRestartTask = () => ['failed','cancelled'].includes(state.task?.status);
const needsNewSource = () => state.task?.status==='failed'&&['invalid_media','unsupported_media','unsupported_media_profile','source_changed'].includes(state.task.error?.code);
const inputsLocked = () => configSaving||state.busy||!!state.pending||!!state.task&&!canRestartTask();
function canProcess(){
  if(state.sample&&!state.archiveActive)return localHost&&sampleInfo?.available===true;
  if(state.archiveActive||!localHost||!state.ready||!state.model||!recordAvailable(state.record))return false;
  if(remoteService())return execution==='debug'?state.model.mock===true:execution==='cloud'&&state.model.mock===false;
  return execution==='debug'?state.model.mock===true:execution==='local'&&state.model.mock===false;
}
function renderExecution(){
  const locked=inputsLocked();
  document.querySelectorAll('[data-execution]').forEach(button=>{
    const selected=!state.sample&&button.dataset.execution===execution;
    button.classList.toggle('selected',selected);button.setAttribute('aria-pressed',String(selected));button.disabled=locked||!!state.sample||(button.dataset.execution==='cloud'&&!cloudReady());
  });
  const demoAvailable=deployment.local_demo===true?!!serviceInfo.demo?.ready:!!state.model?.mock;
  $('debug-mode').disabled=locked||!!state.sample||!demoAvailable;
  $('debug-mode').hidden=!demoAvailable;
  $('debug-mode').setAttribute('aria-pressed',String(execution==='debug'));
  $('debug-mode').textContent=execution==='debug'?'正在体验演示模式':'体验演示模式';
  $('execution-badge').textContent={cloud:'云端',local:'本机',debug:'演示'}[execution];
  const configured=!remoteService()&&localHost&&state.model?.mock===false&&state.ready;
  const remoteReady=cloudReady(),remoteStatus=deployment.connection==='connecting'?'连接中':'未连接';
  $('cloud-availability').textContent=remoteReady?'可以使用':deployment.local_demo===true?remoteStatus:'暂不可用';
  $('cloud-status').textContent=$('cloud-availability').textContent;
  $('local-availability').textContent=configured?'可以使用':'暂未开放';
  $('local-service-status').textContent=configured?'可以使用':'暂未开放';
  $('execution-detail').textContent=execution==='debug'
    ?localDemo()?'本机演示模式：素材保存在本机，使用模拟结果体验操作，不调用远程模型。':'演示模式仅供体验操作流程，生成的片段不代表真实分析结果。'
    :execution==='local'?'使用这台电脑处理视频，素材保留在本机。'
    :remoteReady?'服务已配置。选择视频和画幅，即可开始分析。':'远程服务器未连接，仍可预览素材或使用本机演示模式。';
  $('privacy-title').textContent=execution==='cloud'?'安心创作':'本机处理';
  $('privacy-copy').textContent=execution==='cloud'?'素材加密传输，专注每一段精彩。':'视频在这台电脑上处理。';
  $('analysis-step-copy').textContent=execution==='debug'?'体验片段生成流程':'分析片段与推荐构图';
  $('mode-notice').parentElement.hidden=!state.model?.mock;
  $('cloud-guide').textContent=remoteReady?'服务已配置，直接选择视频开始即可。':'远程服务器未连接，可在下面保存连接信息后重试。';
  $('storage-guide').textContent='任务记录保存在当前浏览器，可随时返回继续编辑。';
  if(state.sample){
    $('execution-badge').textContent='示例';$('execution-detail').textContent='默认示例视频：无需上传，约 10 秒后展示预设高光。仅用于熟悉操作，不调用模型。';
    $('privacy-title').textContent='示例演示';$('privacy-copy').textContent='预设视频与结果都在本机使用。';$('analysis-step-copy').textContent='约 10 秒展示预设片段';
    $('mode-notice').parentElement.hidden=false;
  }
}

function chooseExecution(mode){
  if(inputsLocked()||mode==='cloud'&&!cloudReady())return;
  if(mode!==execution&&state.record)reset();
  execution=mode;try{localStorage.setItem(EXECUTION_STORE,mode);}catch{}
  clearMessage();renderControls();
}
function uid(){ return crypto.randomUUID(); }
function time(value){
  if(!Number.isFinite(Number(value)))return '—';
  const ticks=Math.round(Math.max(0,Number(value))*100);
  return `${String(Math.floor(ticks/6000)).padStart(2,'0')}:${String(Math.floor(ticks/100)%60).padStart(2,'0')}.${String(ticks%100).padStart(2,'0')}`;
}
function basicMock(){return state.task?.result?.mock===true&&state.task.result.engine==='mock-v1';}
function connectSource(path){
  if(state.url||(state.archiveActive&&state.record?.sourceAvailable===false))return;
  $('video').src=safePath(path);$('video').hidden=false;$('empty-state').hidden=true;
  $('video-caption').hidden=false;$('video-name').textContent=state.record.fileName;
  void cacheHistoryVideo($('video').src,state.record,state.task,state.epoch);
}
function size(value){ return value>=1048576?`${(value/1048576).toFixed(1)} MiB`:`${(value/1024).toFixed(1)} KiB`; }
function message(text){ $('message-text').textContent=text; $('global-message').hidden=false; }
function clearMessage(){ $('global-message').hidden=true; }
const errors = {sample_unavailable:'默认示例暂不可用，请重新启动本机页面，或选择本机视频。',upload_not_found:'本机存档缺少原视频，请点击「关联原视频」后继续导出。',task_not_found:'这条任务的完整预测未保存在当前服务，可导入已下载的 JSONL 恢复。',source_changed:'所选视频与存档中的原视频不一致，请选择原文件。',history_unavailable:'本机历史存档暂不可用，请检查本机服务与存档目录。',invalid_history:'历史结果或原视频格式不完整。',configuration_changed:'服务器配置已改变，请重新读取配置，或切回原服务器后查看旧任务。',connection_busy:'正在传输文件，请完成后再更换服务器。',configuration_save_failed:'本机配置保存失败，请检查运行目录的写入权限。',password_required:'请输入本次连接使用的密码。',remote_unavailable:'远程服务器未连接。可稍后重新检查连接，或新建本机演示任务。',network_error:'服务连接中断，请检查网络后重试。',model_unavailable:'分析服务尚未就绪，请稍后重试。',runner_unavailable:'分析服务暂不可用，请稍后重试。',media_tools_unavailable:'预览与导出服务暂不可用，请稍后重试。',mock_media_disabled:'当前演示模式不生成高光或成片。',mock_export_disabled:'当前演示模式不提供文件导出。',unsupported_media:'此媒体测试版本支持不超过 10 分钟、4K、120 fps 的单视频流素材。',unsupported_media_profile:'这段视频的旋转信息、像素比例或音轨起点暂不受支持。请重新选择视频，或重新导出后再导入。',invalid_media:'视频文件无法读取，可能不完整或已损坏。请确认原视频能正常播放后重新选择。',request_too_large:'视频超过服务允许的文件大小，请选择较小文件。',inference_failed:'视频分析失败，请稍后重试或更换视频。',worker_interrupted:'上次处理被中断，可重新创建任务。',no_enabled_segments:'没有选中的高光帧，可改为导出 JSONL。',export_active:'当前已有导出任务，请等待完成后重试。',invalid_segments:'片段时间必须在视频范围内，按原视频顺序排列且不能重叠。'};
function describe(error){ const code=error.code||'network_error'; return errors[code]||'操作未完成，请稍后重试。'; }
function safePath(path){ const url=new URL(path,location.origin); if(url.origin!==location.origin||!url.pathname.startsWith('/api/v1/')) throw new Error('服务返回了非本机资源地址'); return new URL(servicePath(url.pathname+url.search),location.origin).href; }
async function api(path, options={},backend=null){
  if(!localHost) throw Object.assign(new Error('此开发页面仅允许连接本机服务。'),{code:'local_only'});
  let response;
  try{ response=await fetch(servicePath(path,backend),{...options,signal:options.signal||AbortSignal.timeout(150000)}); }catch{ throw Object.assign(new Error('服务连接中断'),{code:'network_error'}); }
  let body; try{body=await response.json();}catch{throw Object.assign(new Error('服务未返回有效数据'),{code:'invalid_response'});}
  if(!response.ok){if(body.error?.code==='remote_unavailable'&&deployment.local_demo===true){if(serviceInfo.remote)serviceInfo.remote.ready=false;deployment.connection='unavailable';renderControls();}throw Object.assign(new Error(body.error?.message||`HTTP ${response.status}`),{code:body.error?.code||'http_error',status:response.status});}
  return body;
}
function post(path,body,key){return api(path,{method:'POST',headers:{'Content-Type':'application/json',...(key?{'Idempotency-Key':key}:{})},body:JSON.stringify(body)});}
function persist(){
  try{localStorage.setItem(STORE,JSON.stringify({records:state.records.slice(0,100),activeId:state.record?.id||null,activeKey:state.record?historyKey(state.record):null,pending:state.pending}));}
  catch{message('浏览器无法保存任务记录，刷新前请保留当前页面。');}
}
function saveRecord(){if(state.record){if(state.record.execution==='cloud'&&!state.record.serverId&&deployment.server_id)state.record.serverId=deployment.server_id; const index=state.records.findIndex(r=>r.id===state.record.id&&r.serverId===state.record.serverId&&(!r.historyId||!state.record.historyId||r.historyId===state.record.historyId)); if(index>=0)state.records[index]={...state.record};else state.records.unshift({...state.record}); state.records=state.records.slice(0,100); }persist();renderHistory();}
function view(name){for(const el of document.querySelectorAll('.view')) el.hidden=el.id!==`${name}-view`;for(const el of document.querySelectorAll('[data-view]')){el.classList.toggle('active',el.dataset.view===name);el.setAttribute('aria-current',el.dataset.view===name?'page':'false');}$('page-name').textContent={editor:'剪辑工作台',history:'任务记录',settings:'使用设置'}[name];}
function renderHistory(){
  $('history-count').textContent=String(state.records.length); const list=$('history-list');list.replaceChildren();
  if(!state.records.length){const empty=document.createElement('div');empty.className='panel empty-list';empty.textContent='还没有任务。导入第一段视频，开始创作。';list.append(empty);return;}
  for(const [index,r] of state.records.entries()){const b=document.createElement('button');b.className='history-card';b.dataset.recordIndex=index;const info=document.createElement('div'),title=document.createElement('strong'),sub=document.createElement('small'),badge=document.createElement('span');title.textContent=r.fileName;sub.textContent=`${r.ratio.join(':')} · ${new Date(r.created).toLocaleString('zh-CN')}`;badge.textContent=r.historyId||r.cached?'本机已保存':recordAvailable(r)?names[r.status]||'继续查看':'查看旧记录';info.append(title,sub);b.append(info,badge);b.disabled=configSaving||state.busy;b.title='查看记录、原视频和已保存结果';b.onclick=()=>{if(state.dirty&&!confirm('切换任务会舍弃尚未应用的片段调整，是否继续？'))return;restore(r);};list.append(b);}
}
function reset(){
  ++state.epoch;clearTimeout(taskTimer);clearTimeout(exportTimer);$('video').pause();if(state.url)URL.revokeObjectURL(state.url);if(state.downloadUrl)URL.revokeObjectURL(state.downloadUrl);state.downloadUrl=null;$('video').removeAttribute('src');$('video').load();
  Object.assign(state,{sample:null,archiveActive:false,historyId:null,metadataOnly:false,file:null,url:null,task:null,plan:null,record:null,exporting:null,autoDownloadId:null,dirty:false,busy:false,crop:false,cropMap:new Map(),previewSegment:null,previewEnded:false,pending:null,ratio:[9,16]});
  $('video').hidden=true;$('empty-state').hidden=false;$('video-caption').hidden=true;$('crop-canvas').hidden=true;$('crop-placeholder').hidden=true;$('file-input').value='';$('video-meta').textContent='尚未导入素材';$('file-summary').textContent='选择视频后即可开始';$('task-state').textContent='等待导入视频';$('task-state').classList.remove('busy');$('export-state').textContent='';$('export-state').classList.remove('busy');$('download').hidden=true;$('upload-progress').hidden=true;$('playhead').textContent='00:00.00';$('resume-task').hidden=true;$('source-view').classList.add('selected');$('crop-view').classList.remove('selected');$('source-view').setAttribute('aria-pressed','true');$('crop-view').setAttribute('aria-pressed','false');clearMessage();renderPlan();renderControls();persist();view('editor');
}
function renderControls(){
  const busy=state.busy||configSaving;
  renderService();
  renderExecution();
  renderRemoteSettings();renderHistoryDetail();
  const locked=inputsLocked();
  $('start-analysis').disabled=(!state.file&&!state.sample)||locked||needsNewSource()||!canProcess();
  $('choose-file').disabled=locked; $('new-project').disabled=busy;
  $('choose-sample').disabled=$('replace-sample').disabled=locked||!sampleInfo?.available;
  $('sample-hint').textContent=sampleInfo?.available?'无需上传 · 约 10 秒返回预设高光 · 不调用模型':'默认示例暂未准备，可先选择本机视频。';
  $('choose-file').textContent=canRestartTask()?'＋ 重新选择视频':'＋ 选择视频';
  $('replace-file').hidden=!state.file&&!state.sample&&!canRestartTask();$('replace-file').disabled=locked;
  $('replace-sample').hidden=!state.file||!!state.sample;
  $('resume-task').disabled=busy;
  document.querySelectorAll('.history-card').forEach(b=>b.disabled=busy);
  $('start-analysis').textContent=state.sample?'✦ 开始预测（示例）':needsNewSource()?'请重新选择视频':execution==='debug'?'✦ 体验分析':canProcess()?'✦ 开始分析':'服务暂不可用';
  document.querySelectorAll('[data-ratio]').forEach(b=>{b.disabled=locked;const chosen=b.dataset.ratio===state.ratio.join(',');b.classList.toggle('selected',chosen);b.setAttribute('aria-pressed',String(chosen));});
  $('export-ratio').textContent=state.ratio.join(':');
  $('cancel-task').hidden=state.task?.status!=='queued';$('retry-task').hidden=needsNewSource()||!canRestartTask()&&!state.pending;
  $('retry-task').disabled=busy||!canProcess();$('crop-view').disabled=!state.plan?.frame_crops.length;
  $('prev-frame').disabled=$('next-frame').disabled=!state.plan;
  $('play-toggle').disabled=$('seek-video').disabled=!$('video').getAttribute('src');
  const exportActive=state.exporting&&ACTIVE.has(state.exporting.status);
  const pendingExport=!!state.record?.pendingExport;
  const historyReadOnly=state.archiveActive&&!state.historyId;
  $('export-format').disabled=!!exportActive||busy||pendingExport;
  let selected=state.plan?.segments||[];
  if(state.dirty){try{selected=readEdits();}catch{}}
  const enabled=selected.filter(s=>s.enabled),empty=!enabled.length;
  $('export-count').textContent=state.plan?`${enabled.length} 段`:'—';
  $('export-duration').textContent=state.plan?`${(enabled.reduce((sum,s)=>sum+s.end_frame_exclusive-s.start_frame,0)*state.plan.metadata.fps_den/state.plan.metadata.fps_num).toFixed(2)} 秒`:'—';
  $('export-resolution').textContent=state.dirty?'应用后确定':state.plan?.output?`${state.plan.output.width} × ${state.plan.output.height}`:'—';
  $('export-button').disabled=(historyReadOnly&&$('export-format').value==='mp4')||(!state.plan&&!(state.archiveActive&&state.task?.result&&$('export-format').value==='jsonl'))||busy||!!exportActive||(!pendingExport&&$('export-format').value==='mp4'&&empty);
  $('export-button').textContent=pendingExport?'↻ 重试上次导出':$('export-format').value==='mp4'?'↓ 拼接导出已选片段':'↓ 导出已选片段 JSONL';
  $('export-hint').textContent=basicMock()?'这是一条空演示结果，可下载原视频或原预测 JSONL；没有高光成片。':pendingExport?'上次创建结果尚未确认。点击重试将继续同一份导出，不会重复创建。':!state.plan?'完成分析和预览后即可导出。':empty?'请勾选要拼接的片段，或点击片段旁的「单独导出」。空选择仍可导出 JSONL。':'按原视频顺序拼接，导出前自动应用调整；文件生成后自动下载，也可点击下载按钮重试。';
  for(const [id,on] of [['step-import',!state.task],['step-analyze',!!state.task&&state.task.status!=='succeeded'],['step-export',state.task?.status==='succeeded']])$(id).classList.toggle('current',on);
  $('reset-segments').disabled=historyReadOnly||!state.plan||busy||!!exportActive||pendingExport;$('apply-edits').disabled=historyReadOnly||!state.dirty||busy||!!exportActive||pendingExport;
  document.querySelectorAll('.segment-row input').forEach(el=>el.disabled=historyReadOnly||busy||!!exportActive||pendingExport);
  document.querySelectorAll('.segment-export').forEach(el=>el.disabled=historyReadOnly||!state.record||busy||!!exportActive||pendingExport);
}
async function checkService(){
  if(checkingService)return;checkingService=true;clearTimeout(serviceTimer);
  try { deployment=await api('/api/v1/deployment'); } catch { deployment={location:'local'}; }
  try{
    const info=async backend=>{const [model,health]=await Promise.all([api('/api/v1/model',{signal:AbortSignal.timeout(5000)},backend),api('/ready',{signal:AbortSignal.timeout(5000)},backend).catch(()=>({ready:false}))]);return{model,ready:!!model.available&&!!health.ready};};
    if(deployment.local_demo===true){
      const unavailable={model:null,ready:false};[serviceInfo.remote,serviceInfo.demo]=await Promise.all([info('remote').catch(()=>unavailable),info('demo').catch(()=>unavailable)]);
      if(!state.task&&!state.pending&&!state.file&&!state.record&&execution==='cloud'&&!cloudReady())execution='debug';
      useActiveService();
    }else{
      const current=await info(null);state.model=current.model;state.ready=current.ready;
      if(remoteService()&&!state.task&&!state.pending)execution=state.model.mock?'debug':'cloud';
    }
  }catch(error){
    state.ready=false;$('service-dot').className='status-dot offline';$('service-label').textContent='连接已中断';
    $('mode-notice').textContent=describe(error);$('settings-ready').textContent='连接失败';
    $('mode-explanation').textContent='暂时无法连接服务，请重新检查连接。';
  }
  checkingService=false;renderControls();renderHistory();
  if(deployment.connection==='connecting')serviceTimer=setTimeout(checkService,2000);
}
async function refreshService(){if(deployment.local_demo===true){try{await post('/api/v1/deployment',{});}catch{}}await checkService();}

function selectFile(file){
  if(!file||inputsLocked())return;
  if(!/\.(mp4|mov|mkv|webm|avi)$/i.test(file.name)){message('请选择 MP4、MOV、MKV、WEBM 或 AVI 视频文件。');return;}
  if(!file.size||file.size>512*1024*1024){message('视频不能为空，且大小不能超过 512 MiB。');return;}
  if(state.sample||canRestartTask()||state.record&&!state.task){const ratio=[...state.ratio];reset();state.ratio=ratio;}
  clearMessage();if(state.url)URL.revokeObjectURL(state.url);state.file=file;state.url=URL.createObjectURL(file);$('video').src=state.url;$('video').hidden=false;$('empty-state').hidden=true;$('video-caption').hidden=false;$('video-name').textContent=file.name;$('file-summary').textContent=`${file.name} · ${size(file.size)}`;$('video-meta').textContent='正在读取视频信息…';$('task-state').textContent='素材已就绪，选择画幅后开始分析';renderControls();
}
function upload(file){return new Promise((resolve,reject)=>{
  const xhr=new XMLHttpRequest();xhr.open('POST',servicePath(`/api/v1/uploads?filename=${encodeURIComponent(file.name)}`));xhr.setRequestHeader('Content-Type','application/octet-stream');xhr.timeout=600000;
  xhr.upload.onprogress=e=>{if(e.lengthComputable){const pct=Math.round(e.loaded/e.total*100);$('upload-progress').value=pct;$('task-state').textContent=pct===100?'正在上传并保存素材…':`正在${remoteService()&&!localDemo()?'上传远程':'导入本机'} · ${pct}%`;}};
  xhr.onload=()=>{let body;try{body=JSON.parse(xhr.responseText);}catch{reject(Object.assign(new Error('上传响应无效'),{code:'invalid_response'}));return;}if(xhr.status>=200&&xhr.status<300)resolve(body);else reject(Object.assign(new Error(body.error?.message),{code:body.error?.code}));};
  xhr.onerror=xhr.ontimeout=()=>reject(Object.assign(new Error('导入连接中断'),{code:'network_error'}));xhr.send(file);
});}
async function start(){
  if(state.sample&&!state.archiveActive){await startSample();return;}
  if(state.pending&&!recordAvailable(state.pending)){message(errors.configuration_changed);return;}
  if(configSaving||state.busy||needsNewSource()||!canProcess())return;const processingServerId=state.pending?.serverId||state.record?.serverId||deployment.server_id;state.busy=true;clearMessage();renderControls();renderHistory();
  try{
    if(!state.pending){let uploadId=state.record?.uploadId;if(!uploadId){if(!state.file)throw new Error('请先选择视频');$('upload-progress').hidden=false;const result=await upload(state.file);uploadId=result.upload_id;await saveHistorySource(state.file,result,execution==='cloud'?processingServerId:deployment.local_history_id||'debug');}
      state.pending={execution,serverId:execution==='cloud'?processingServerId:undefined,uploadId,ratio:[...state.ratio],fileName:state.file?.name||state.record.fileName,key:uid()};persist();}
    $('upload-progress').hidden=true;$('task-state').textContent='正在创建分析任务…';
    const pending=state.pending;const task=await post('/api/v1/tasks',{api_version:'1',upload_id:pending.uploadId,target_ratio:pending.ratio},pending.key);
    state.record={execution:pending.execution||execution,serverId:pending.serverId,id:task.task_id,uploadId:pending.uploadId,fileName:pending.fileName,ratio:pending.ratio,created:task.created_at,status:task.status};state.pending=null;state.plan=null;state.exporting=null;state.dirty=false;state.record.edits=null;saveRecord();renderPlan();state.busy=false;handleTask(task);pollTask(state.epoch);
  }catch(error){message(describe(error));$('task-state').textContent=state.pending?'任务创建未确认，重试将复用同一请求。':'导入未完成，可重新开始。';}
  finally{state.busy=false;$('upload-progress').hidden=true;renderControls();renderHistory();}
}
function handleTask(task){state.task=task;if(task.status==='succeeded')void cacheHistory(state.record,task,null,state.epoch);state.record.status=task.status;saveRecord();$('task-state').classList.toggle('busy',ACTIVE.has(task.status));$('task-state').textContent=names[task.status]||task.status;
  if(task.status==='running')$('task-state').textContent='正在分析视频，请稍候…';
  if(task.status==='succeeded'){$('task-state').textContent=task.result?.mock?'演示已完成 · 未进行真实分析':task.result?.predictions.length?'高光分析完成':'分析完成 · 未检测到高光';}
  if(task.status==='failed'){$('task-state').textContent=describe(task.error);}
  if(task.engine==='preset-demo-v1'){
    if(task.status==='running')$('task-state').textContent='示例演示进行中 · 约 10 秒后展示预设高光';
    if(task.status==='succeeded')$('task-state').textContent='示例演示完成 · 已载入预设高光，未调用模型';
  }
  renderControls();
}
async function pollTask(epoch){
  clearTimeout(taskTimer);if(epoch!==state.epoch||!state.task)return;
  if(!ACTIVE.has(state.task.status)){if(state.task.status==='succeeded'&&!state.plan)await loadPlan(epoch);return;}
  taskTimer=setTimeout(async()=>{try{const task=await api(`/api/v1/tasks/${state.task.task_id}`);if(epoch!==state.epoch)return;handleTask(task);pollTask(epoch);}catch(error){if(epoch!==state.epoch)return;message(describe(error));$('resume-task').hidden=false;}},1500);
}
async function loadPlan(epoch){
  if(basicMock()){
    connectSource(`/api/v1/tasks/${state.task.task_id}/source`);
    renderPlan();renderControls();return true;
  }
  try{const path=`/api/v1/tasks/${state.task.task_id}/preview`;const plan=state.record.edits?await post(path,{api_version:'1',segments:state.record.edits}):await api(path);if(epoch!==state.epoch)return;state.plan=plan;state.cropMap=new Map(plan.frame_crops.map(f=>[f.frame,f.crop]));state.dirty=false;
    connectSource(plan.source_url);
    $('video-meta').textContent=`${plan.metadata.width} × ${plan.metadata.height} · ${time(plan.metadata.duration_seconds)} · ${plan.metadata.has_audio?'有音轨':'无音轨'}`;renderPlan();renderControls();drawCrop();void cacheHistory(state.record,state.task,plan,epoch);return true;
  }catch(error){if(epoch!==state.epoch)return;message(describe(error));$('timeline-summary').textContent='预览暂不可用';$('resume-task').hidden=false;return false;}
}
function renderPlan(){
  const plan=state.plan,list=$('segment-list'),timeline=$('timeline-blocks');list.replaceChildren();timeline.replaceChildren();
  if(state.crop)$('video').pause();state.previewSegment=null;state.previewEnded=false;updatePlayhead();
  $('edit-actions').hidden=!plan?.segments.length;$('segment-count').textContent=String(plan?.suggestions.length||0);
  $('timeline-middle').textContent=plan?time(plan.metadata.duration_seconds/2):'—';$('timeline-end').textContent=plan?time(plan.metadata.duration_seconds):'—';
  $('export-count').textContent=plan?`${plan.segments.filter(s=>s.enabled).length} 段`:'—';$('export-duration').textContent=plan?`${plan.duration_seconds.toFixed(2)} 秒`:'—';$('export-resolution').textContent=plan?.output?`${plan.output.width} × ${plan.output.height}`:'—';
  $('timeline-summary').textContent=basicMock()?'演示已完成':plan?`已选 ${plan.segments.filter(s=>s.enabled).length} 段 · ${plan.duration_seconds.toFixed(2)} 秒`:'等待分析';
  if(!plan?.segments.length){const empty=document.createElement('div');empty.className='empty-list';empty.textContent=basicMock()?'演示已完成。当前模式不生成高光片段。':plan?'未发现高光片段，可以换一段视频重试。':'完成分析后，可以选择片段并微调起止时间。';list.append(empty);const note=document.createElement('div');note.className='timeline-empty';note.textContent=basicMock()?'演示模式不生成高光时间轴':plan?'当前没有高光片段':'分析完成后，高光片段将在这里呈现';timeline.append(note);return;}
  const fps=plan.metadata.fps_num/plan.metadata.fps_den;
  for(const [index,segment] of plan.segments.entries()){
    const row=document.createElement('div');row.className='segment-row';row.dataset.sid=segment.suggestion_id;
    const check=document.createElement('input');check.type='checkbox';check.checked=segment.enabled;check.className='segment-enabled';check.setAttribute('aria-label',`选择片段 ${index+1}`);
    const title=document.createElement('div');title.className='segment-title';title.textContent=`高光 ${String(index+1).padStart(2,'0')}`;const duration=document.createElement('small');duration.textContent=`${((segment.end_frame_exclusive-segment.start_frame)/fps).toFixed(2)} 秒`;title.append(duration);
    row.append(check,title);
    for(const [field,label] of [['start_frame','起点 / 秒'],['end_frame_exclusive','终点 / 秒']]){const wrap=document.createElement('label');wrap.textContent=label;const input=document.createElement('input');input.type='number';input.min='0';input.max=String(plan.metadata.duration_seconds);input.step='any';input.value=String(Number((segment[field]/fps).toFixed(6)));input.dataset.field=field;input.setAttribute('aria-label',`片段 ${index+1} ${label}`);wrap.append(input);row.append(wrap);}
    const actions=document.createElement('div');actions.className='segment-actions';
    const seek=document.createElement('button');seek.className='icon-button';seek.textContent='▷';seek.setAttribute('aria-label',`预览片段 ${index+1}`);seek.onclick=()=>{if(!state.crop||segment.enabled)seekVideo(segment.start_frame/fps);};
    const download=document.createElement('button');download.className='segment-export';download.textContent='单独导出';download.setAttribute('aria-label',`单独导出高光 ${index+1} 为 MP4`);download.onclick=()=>createExport(segment.suggestion_id);
    actions.append(seek,download);row.append(actions);
    row.addEventListener('input',()=>{state.dirty=true;$('download').hidden=true;renderControls();});list.append(row);
    const block=document.createElement('button');block.className=`timeline-block${segment.enabled?'':' off'}`;block.style.left=`${segment.start_frame/plan.metadata.frame_count*100}%`;block.style.width=`${(segment.end_frame_exclusive-segment.start_frame)/plan.metadata.frame_count*100}%`;block.textContent=String(index+1).padStart(2,'0');block.setAttribute('aria-label',`跳转高光 ${index+1}，${time(segment.start_frame/fps)}`);block.onclick=seek.onclick;timeline.append(block);
  }
}
function readEdits(){
  const fps=state.plan.metadata.fps_num/state.plan.metadata.fps_den;let previous=-1;
  return [...document.querySelectorAll('.segment-row')].map(row=>{const a=row.querySelector('[data-field=start_frame]'),b=row.querySelector('[data-field=end_frame_exclusive]');const start=Number(a.value),end=Number(b.value);const from=Math.round(start*fps),to=Math.round(end*fps);
    if(a.value===''||b.value===''||!Number.isFinite(start)||!Number.isFinite(end)||from<0||to<=from||to>state.plan.metadata.frame_count||from<previous)throw Object.assign(new Error('片段时间无效'),{code:'invalid_segments'});previous=to;
    return {suggestion_id:row.dataset.sid,start_frame:from,end_frame_exclusive:to,enabled:row.querySelector('.segment-enabled').checked};});
}
async function saveEdits(edits,epoch){
  const plan=await post(`/api/v1/tasks/${state.task.task_id}/preview`,{api_version:'1',segments:edits});if(epoch!==state.epoch)return false;
  state.plan=plan;state.record.edits=edits;state.record.exportId=null;state.record.exportContext=null;state.exporting=null;state.autoDownloadId=null;
  $('download').hidden=true;$('export-state').textContent='';state.cropMap=new Map(plan.frame_crops.map(f=>[f.frame,f.crop]));state.dirty=false;
  saveRecord();renderPlan();drawCrop();return true;
}
async function applyEdits(resetToSuggested=false){
  if(configSaving||!state.plan||state.busy||state.record?.pendingExport||ACTIVE.has(state.exporting?.status))return;
  const epoch=state.epoch;state.busy=true;renderControls();clearMessage();
  try{await saveEdits(resetToSuggested?state.plan.suggestions.map(s=>({...s})):readEdits(),epoch);}
  catch(error){if(epoch===state.epoch)message(describe(error));}
  finally{if(epoch===state.epoch){state.busy=false;renderControls();}}
}
function timelineDuration(){return state.plan?.metadata.duration_seconds||(Number.isFinite($('video').duration)?$('video').duration:0);}
function updatePlayhead(){
  const video=$('video'),duration=timelineDuration(),current=Math.max(0,Math.min(duration,video.currentTime||0)),pointer=$('timeline-playhead');
  $('playhead').textContent=time(video.currentTime);$('seek-video').value=String(video.currentTime);
  pointer.hidden=!state.plan?.segments?.length||!video.getAttribute('src');
  pointer.style.left=`${duration?current/duration*100:0}%`;pointer.setAttribute('aria-valuemax',String(duration));pointer.setAttribute('aria-valuenow',String(Number(current.toFixed(3))));pointer.setAttribute('aria-valuetext',`${time(current)} / ${time(duration)}`);
}
function seekVideo(seconds){
  const video=$('video');video.pause();state.previewSegment=null;state.previewEnded=false;
  video.currentTime=Math.max(0,Math.min(timelineDuration(),seconds));drawCrop();
}
function prepareCropPlayback(){
  if(!state.crop||!state.plan)return true;
  const video=$('video'),fps=state.plan.metadata.fps_num/state.plan.metadata.fps_den,segments=state.plan.segments.filter(s=>s.enabled);
  if(!segments.length){video.pause();return false;}
  const frame=Math.floor(video.currentTime*fps+0.0001);
  let segment;
  if(state.previewEnded&&state.previewSegment){
    const index=segments.findIndex(s=>s.suggestion_id===state.previewSegment.suggestion_id);segment=segments[(index+1)%segments.length];
    video.currentTime=segment.start_frame/fps;
  }else{
    segment=segments.find(s=>s.start_frame<=frame&&frame<s.end_frame_exclusive);
    if(!segment){segment=segments.find(s=>s.start_frame>frame)||segments[0];video.currentTime=segment.start_frame/fps;}
  }
  state.previewSegment=segment;state.previewEnded=false;return true;
}
function drawCrop(){
  const video=$('video');updatePlayhead();if(!state.crop||!state.plan)return;
  const fps=state.plan.metadata.fps_num/state.plan.metadata.fps_den,clock=video.currentTime;
  const segment=state.previewSegment;
  if(segment&&(!video.paused||video.ended)&&clock*fps+0.0001>=segment.end_frame_exclusive){
    // End is exclusive. Keep the last cropped frame visible instead of entering the gap.
    video.pause();state.previewEnded=true;video.currentTime=(segment.end_frame_exclusive-1)/fps;updatePlayhead();return;
  }
  const frame=Math.min(state.plan.metadata.frame_count-1,Math.floor(clock*fps+0.0001)),box=state.cropMap.get(frame);
  $('crop-placeholder').hidden=!!box;$('crop-canvas').hidden=!box;if(!box||video.readyState<2||video.seeking)return;
  const canvas=$('crop-canvas');if(canvas.width!==box[2])canvas.width=box[2];if(canvas.height!==box[3])canvas.height=box[3];canvas.getContext('2d').drawImage(video,...box,0,0,canvas.width,canvas.height);
}
function videoFrame(){drawCrop();$('video').requestVideoFrameCallback(videoFrame);}
function playbackTick(){drawCrop();if(!$('video').paused)playbackAnimation=requestAnimationFrame(playbackTick);}
function exportContext(suggestionId,segments,format){
  const index=state.plan.segments.findIndex(s=>s.suggestion_id===suggestionId),single=suggestionId!==null;
  const label=single?`高光 ${String(index+1).padStart(2,'0')}`:`已选 ${segments.filter(s=>s.enabled).length} 段高光`;
  const source=(state.record.fileName||'highlight').replace(/\.[^.]+$/,'').replace(/[<>:"/\\|?*\x00-\x1f]/g,'_').slice(0,80);
  return {kind:single?'single':'selection',suggestionId,label,filename:`${source}-${single?label:`高光拼接-${segments.filter(s=>s.enabled).length}段`}.${format}`};
}
async function createExport(suggestionId=null){
  if(state.archiveActive&&suggestionId===null&&$('export-format').value==='jsonl'){await exportHistoryJsonl();return;}
  if(state.archiveActive&&!state.historyId){message('请启动本机入口后，用已保存结果生成 MP4；原预测 JSONL 和已缓存成片可直接下载。');return;}
  if(configSaving||!state.plan||!state.record||state.busy||ACTIVE.has(state.exporting?.status))return;
  const epoch=state.epoch;state.busy=true;renderControls();clearMessage();
  try{
    let pending=state.record.pendingExport;
    if(!pending){
      const edits=state.dirty?readEdits():state.plan.segments.map(s=>({...s})),single=suggestionId!==null;
      const target=single?edits.find(s=>s.suggestion_id===suggestionId):null;
      if(single&&!target)throw Object.assign(new Error('Unknown segment'),{code:'invalid_segments'});
      const format=single?'mp4':$('export-format').value,segments=single?[{...target,enabled:true}]:edits;
      if(format==='mp4'&&!segments.some(s=>s.enabled))throw Object.assign(new Error('Empty selection'),{code:'no_enabled_segments'});
      const context=exportContext(suggestionId,segments,format);
      if(state.dirty&&!await saveEdits(edits,epoch))return;
      pending={key:uid(),request:{api_version:'1',task_id:state.task.task_id,format,segments},context};
      clearTimeout(exportTimer);state.exporting=null;state.autoDownloadId=null;state.record.exportId=null;state.record.exportContext=context;
      state.record.pendingExport=pending;saveRecord();$('download').hidden=true;
    }
    $('export-state').textContent=`${pending.context?.label||'所选片段'}：正在创建导出…`;
    const item=await post('/api/v1/exports',pending.request,pending.key);if(epoch!==state.epoch)return;
    state.record.pendingExport=null;state.record.exportId=item.export_id;state.record.exportLocation=state.historyId?'history':'live';state.record.exportContext=pending.context||null;state.autoDownloadId=item.export_id;
    saveRecord();handleExport(item);pollExport(epoch);
  }catch(error){
    if(epoch!==state.epoch)return;message(describe(error));
    if(error.code!=='network_error'){state.record.pendingExport=null;saveRecord();}
    $('export-state').classList.remove('busy');$('export-state').textContent=state.record.pendingExport?'创建结果未确认，请点击「重试上次导出」。':'导出未开始，请检查片段设置后重试。';
  }finally{if(epoch===state.epoch){state.busy=false;renderControls();}}
}
function handleExport(item){state.exporting=item;$('download').hidden=true;$('export-state').classList.toggle('busy',ACTIVE.has(item.status));
  const context=state.record?.exportContext,label=context?.label||'所选片段';
  $('export-state').textContent={queued:`${label}：导出排队中…`,running:`${label}：正在生成文件…`,succeeded:`${label} · ${item.mock?'模拟文件':'文件'}已生成 · ${size(item.artifact?.size_bytes||0)}`,failed:`${label}：${describe(item.error||{})}`}[item.status];
  if(item.status==='succeeded'){
    void cacheHistoryArtifact(item,state.record,state.epoch);
    const link=$('download');link.href=safePath(item.artifact.url);link.download=context?.filename||`highlight-${item.export_id.slice(0,8)}.${item.format}`;
    link.textContent=`↓ 下载 ${item.mock?'模拟 ':''}${label} ${item.format.toUpperCase()}`;link.hidden=false;
    if(state.autoDownloadId===item.export_id){state.autoDownloadId=null;link.click();}
  }else if(item.status==='failed')state.autoDownloadId=null;
  renderControls();
}
async function pollExport(epoch){
  clearTimeout(exportTimer);if(epoch!==state.epoch||!state.exporting||!ACTIVE.has(state.exporting.status))return;
  const id=state.exporting.export_id;
  exportTimer=setTimeout(async()=>{try{const item=await api(`/api/v1/exports/${id}`);if(epoch!==state.epoch||state.exporting?.export_id!==id)return;handleExport(item);pollExport(epoch);}catch(error){if(epoch!==state.epoch||state.exporting?.export_id!==id)return;message(describe(error));$('export-state').textContent='导出状态连接中断，点击「重新连接任务」恢复。';$('resume-task').hidden=false;}},1500);
}
async function restore(record){
  if(configSaving)return;
  reset();view('editor');execution=record.execution||'debug';state.record={...record};state.sample=record.sample&&sampleInfo?.sample?.sample_id===record.uploadId?sampleInfo.sample:null;state.ratio=[...record.ratio];state.busy=true;renderControls();const epoch=state.epoch;
  $('file-summary').textContent=record.fileName;$('task-state').textContent='正在打开历史记录…';
  const localStored=record.historyId&&record.historyId!==deployment.local_history_id;
  const live=!!state.sample||recordAvailable(record)&&!localStored&&(execution!=='cloud'||cloudReady());
  try{
    if(!live)throw new Error('Use local history');
    const task=await api(`/api/v1/tasks/${record.id}`);if(epoch!==state.epoch)return;handleTask(task);if(task.status==='succeeded')await loadPlan(epoch);else pollTask(epoch);
    if(record.exportId&&record.exportLocation!=='history'){try{const item=await api(`/api/v1/exports/${record.exportId}`);if(epoch!==state.epoch)return;handleExport(item);pollExport(epoch);}catch{await restoreHistoryArtifact(record,epoch);}}
  }catch{
    if(epoch!==state.epoch)return;
    await restoreLocalHistory(record,epoch);
  }finally{if(epoch===state.epoch){state.busy=false;renderControls();}}
}
$('dismiss-message').onclick=clearMessage;
document.querySelectorAll('[data-view]').forEach(b=>b.onclick=()=>view(b.dataset.view));
$('refresh-service').onclick=$('settings-refresh').onclick=refreshService;
$('mode-help').onclick=$('execution-guide').onclick=()=>view('settings');
for(const button of document.querySelectorAll('[data-execution]'))button.onclick=()=>chooseExecution(button.dataset.execution);
$('debug-mode').onclick=()=>chooseExecution('debug');
$('choose-file').onclick=$('replace-file').onclick=()=>{$('file-input').value='';$('file-input').click();};$('file-input').onchange=e=>selectFile(e.target.files[0]);
$('dropzone').ondragover=e=>{e.preventDefault();if(!inputsLocked())$('dropzone').classList.add('dragover');};
$('dropzone').ondragleave=()=>$('dropzone').classList.remove('dragover');$('dropzone').ondrop=e=>{e.preventDefault();$('dropzone').classList.remove('dragover');if(e.dataTransfer.files.length!==1){message('请一次选择一个视频，每段视频建立独立任务。');return;}selectFile(e.dataTransfer.files[0]);};
for(const b of document.querySelectorAll('[data-ratio]'))b.onclick=()=>{state.ratio=b.dataset.ratio.split(',').map(Number);renderControls();};
$('start-analysis').onclick=$('retry-task').onclick=start;
$('new-project').onclick=()=>{if(state.task||state.file||state.pending||state.sample)$('new-dialog').showModal();else $('file-input').click();};
$('new-dialog').addEventListener('close',()=>{if($('new-dialog').returnValue==='confirm')reset();});
$('cancel-task').onclick=async()=>{const epoch=state.epoch;try{const task=await post(`/api/v1/tasks/${state.task.task_id}/cancel`,{});if(epoch!==state.epoch)return;handleTask(task);}catch(error){message(describe(error));}};
$('resume-task').onclick=()=>{if(state.busy)return;if(state.dirty&&!confirm('重新连接会舍弃尚未应用的片段调整，是否继续？'))return;if(state.record)restore({...state.record});else if(state.pending)start();};
$('apply-edits').onclick=()=>applyEdits();$('reset-segments').onclick=()=>applyEdits(true);$('export-button').onclick=()=>createExport();$('export-format').onchange=renderControls;
$('source-view').onclick=()=>{state.crop=false;state.previewSegment=null;state.previewEnded=false;$('crop-canvas').hidden=true;$('crop-placeholder').hidden=true;$('source-view').classList.add('selected');$('crop-view').classList.remove('selected');$('source-view').setAttribute('aria-pressed','true');$('crop-view').setAttribute('aria-pressed','false');};
$('crop-view').onclick=()=>{state.crop=true;seekVideo($('video').currentTime);prepareCropPlayback();$('crop-view').classList.add('selected');$('source-view').classList.remove('selected');$('crop-view').setAttribute('aria-pressed','true');$('source-view').setAttribute('aria-pressed','false');drawCrop();};
for(const [id,direction] of [['prev-frame',-1],['next-frame',1]])$(id).onclick=()=>{const v=$('video'),fps=state.plan.metadata.fps_num/state.plan.metadata.fps_den;seekVideo(Math.min((state.plan.metadata.frame_count-1)/fps,(Math.floor(v.currentTime*fps+0.0001)+direction)/fps));};
$('play-toggle').onclick=async()=>{try{if($('video').paused)await $('video').play();else $('video').pause();}catch{message('视频暂时无法播放，请检查文件编码。');}};
$('video').addEventListener('play',()=>{if(!prepareCropPlayback())return;$('play-toggle').textContent='Ⅱ';$('play-toggle').setAttribute('aria-label','暂停视频');if(!('requestVideoFrameCallback'in $('video')))playbackAnimation=requestAnimationFrame(playbackTick);});
$('video').addEventListener('pause',()=>{cancelAnimationFrame(playbackAnimation);$('play-toggle').textContent='▷';$('play-toggle').setAttribute('aria-label','播放视频');});
$('seek-video').oninput=e=>seekVideo(Number(e.target.value));
function seekTimeline(clientX){const rect=$('timeline').getBoundingClientRect();seekVideo((clientX-rect.left)/rect.width*timelineDuration());}
$('timeline').addEventListener('pointerdown',event=>{
  if(event.button!==0||!state.plan?.segments?.length||!$('video').getAttribute('src')||event.target.closest('.timeline-block'))return;
  event.preventDefault();timelinePointerId=event.pointerId;$('timeline').setPointerCapture(event.pointerId);$('timeline-playhead').focus({preventScroll:true});seekTimeline(event.clientX);
});
$('timeline').addEventListener('pointermove',event=>{if(event.pointerId===timelinePointerId)seekTimeline(event.clientX);});
for(const name of ['pointerup','pointercancel','lostpointercapture'])$('timeline').addEventListener(name,event=>{if(event.pointerId===timelinePointerId)timelinePointerId=null;});
$('timeline-playhead').addEventListener('keydown',event=>{
  const fps=state.plan?.metadata.fps_num/state.plan?.metadata.fps_den,step=Number.isFinite(fps)?(event.shiftKey?10:1)/fps:.1;
  const moves={ArrowLeft:$('video').currentTime-step,ArrowRight:$('video').currentTime+step,Home:0,End:timelineDuration()};
  if(Object.hasOwn(moves,event.key)){event.preventDefault();seekVideo(moves[event.key]);}
});
$('video').addEventListener('loadedmetadata',()=>{$('seek-video').max=String($('video').duration);renderControls();if(!state.plan)$('video-meta').textContent=`${$('video').videoWidth} × ${$('video').videoHeight} · ${time($('video').duration)}`;drawCrop();});
$('video').addEventListener('error',()=>{if($('video').getAttribute('src'))message('浏览器暂时无法预览此视频，可能是编码不兼容或文件不完整。可以尝试提交分析，或重新选择视频。');});
$('video').addEventListener('timeupdate',drawCrop);$('video').addEventListener('seeked',drawCrop);
window.addEventListener('beforeunload',e=>{if(state.busy||state.dirty){e.preventDefault();e.returnValue='';}});

function configLocked(){return configSaving||state.busy||!!state.pending||ACTIVE.has(state.exporting?.status)||!!state.record?.pendingExport;}
function configStatus(text,error=false){configNotice=text;configNoticeError=error;$('remote-config-status').textContent=text;$('remote-config-status').classList.toggle('error',error);}
function renderRemoteSettings(){
  const supported=deployment.remote_config===true;
  $('remote-config-panel').hidden=!supported;$('remote-config-unavailable').hidden=supported;
  const locked=configLocked();
  for(const field of $('remote-config-form').querySelectorAll('input,select,button'))field.disabled=locked;
  $('remote-trust').disabled=locked;
  $('remote-password-row').hidden=$('remote-auth').value!=='password';
  $('remote-key-help').hidden=$('remote-auth').value!=='key';
  const issue=deployment.connection_error;
  $('remote-host-trust').hidden=!supported||issue?.code!=='host_confirmation_required';
  $('remote-fingerprint').textContent=issue?.fingerprint||'';
  if(supported&&!configSaving){
    const status=configNoticeError?configNotice:issue?.message||(deployment.connection==='connecting'?'配置已保存，正在连接服务器…':deployment.connection==='connected'?'连接已建立；分析服务是否可用以服务状态为准。':configNotice||'配置保存在本机，修改后点击保存并连接。');
    $('remote-config-status').textContent=locked?'请先完成当前提交、上传或导出操作，再修改服务器配置。':status;
    $('remote-config-status').classList.toggle('error',configNoticeError||!!issue);
  }
}
async function loadRemoteSettings(){
  if(deployment.remote_config!==true){renderRemoteSettings();return;}
  try{
    remoteSettings=await api('/api/v1/remote-config');const c=remoteSettings.config;
    for(const [field,id] of Object.entries({host:'remote-host',ssh_port:'remote-port',user:'remote-user',auth_mode:'remote-auth',remote_root:'remote-root',remote_python:'remote-python'}))$(id).value=c[field];
    $('remote-password').value='';configNotice='';configNoticeError=false;renderRemoteSettings();
  }catch(error){configStatus(describe(error),true);}
}
async function saveRemoteSettings(trust=false){
  if(configLocked()||!remoteSettings)return;
  if(!$('remote-config-form').checkValidity()){$('remote-config-form details').open=true;$('remote-config-form').reportValidity();return;}
  if(!trust&&(state.file||state.task||state.dirty)&&!confirm('保存连接会退出当前剪辑工作区；已创建的任务记录仍会保留。是否继续？'))return;
  const config={host:$('remote-host').value.trim(),ssh_port:Number($('remote-port').value),user:$('remote-user').value.trim(),auth_mode:$('remote-auth').value,remote_root:$('remote-root').value.trim(),remote_python:$('remote-python').value.trim()};
  const body={api_version:'1',config,revision:remoteSettings.revision};
  if(config.auth_mode==='password')body.password=$('remote-password').value;
  if(trust)body.trust_fingerprint=deployment.connection_error?.fingerprint;
  configSaving=true;configStatus('正在保存连接配置…');renderControls();
  try{
    const result=await post('/api/v1/remote-config',body);
    reset();view('settings');execution='debug';remoteSettings=result;configNotice='配置已保存，正在尝试连接。';
    while(checkingService)await new Promise(resolve=>setTimeout(resolve,25));
    await checkService();
  }catch(error){configStatus(error.code==='invalid_request'?'请检查服务器地址、端口、用户名和高级设置。':describe(error),true);}
  finally{delete body.password;$('remote-password').value='';configSaving=false;renderControls();}
}
$('remote-config-form').onsubmit=event=>{event.preventDefault();saveRemoteSettings();};
$('remote-auth').onchange=()=>{$('remote-password').value='';renderRemoteSettings();};
$('remote-reload').onclick=loadRemoteSettings;
$('remote-trust').onclick=()=>saveRemoteSettings(true);

async function loadSample(){
  try{sampleInfo=await api('/api/v1/demo-sample',{signal:AbortSignal.timeout(5000)});}catch{sampleInfo=null;}
  renderControls();
}
function selectSample(){
  if(inputsLocked()||!sampleInfo?.available)return;
  const ratio=[...state.ratio];reset();state.ratio=ratio;state.sample=sampleInfo.sample;
  $('video').src=safePath(state.sample.source_url);$('video').hidden=false;$('empty-state').hidden=true;$('video-caption').hidden=false;
  $('video-name').textContent=state.sample.title;$('file-summary').textContent=state.sample.filename+' · 预设示例';
  $('task-state').textContent='示例已就绪，点击预测体验约 10 秒演示';
  view('editor');renderControls();
}
async function startSample(){
  if(configSaving||state.busy||!canProcess()||state.task&&!canRestartTask())return;
  state.busy=true;clearMessage();renderControls();const epoch=state.epoch;
  try{
    if(!state.pending){state.pending={sample:true,sampleId:state.sample.sample_id,historyId:state.sample.history_id,execution:'debug',ratio:[...state.ratio],fileName:state.sample.filename,key:uid()};persist();}
    const pending=state.pending;
    const task=await post('/api/v1/demo-sample/tasks',{api_version:'1',sample_id:pending.sampleId,target_ratio:pending.ratio},pending.key);
    if(epoch!==state.epoch)return;
    state.record={sample:true,execution:'debug',historyId:pending.historyId,id:task.task_id,uploadId:task.video_id,fileName:pending.fileName,ratio:pending.ratio,created:task.created_at,status:task.status};
    state.pending=null;state.busy=false;saveRecord();handleTask(task);pollTask(epoch);
  }catch(error){if(epoch===state.epoch){message(describe(error));$('task-state').textContent=state.pending?'演示创建未确认，重试将继续同一任务。':'示例暂不可用，请重新选择。';}}
  finally{if(epoch===state.epoch){state.busy=false;renderControls();}}
}
$('choose-sample').onclick=$('replace-sample').onclick=selectSample;


const historyCache={
  promise:null,
  open(){if(!this.promise)this.promise=new Promise((resolve,reject)=>{const request=indexedDB.open('highlight-studio-offline-v1',1);request.onupgradeneeded=()=>{for(const name of ['records','sources','artifacts']){const store=request.result.createObjectStore(name);if(name==='records')store.createIndex('taskId','task.task_id');}};request.onsuccess=()=>resolve(request.result);request.onerror=()=>reject(request.error);request.onblocked=()=>reject(new Error('Cache blocked'));});return this.promise;},
  async get(store,key){const db=await this.open();return new Promise((resolve,reject)=>{const request=db.transaction(store).objectStore(store).get(key);request.onsuccess=()=>resolve(request.result);request.onerror=()=>reject(request.error);});},
  async put(store,key,value){const db=await this.open();return new Promise((resolve,reject)=>{const transaction=db.transaction(store,'readwrite');transaction.objectStore(store).put(value,key);transaction.oncomplete=()=>resolve();transaction.onerror=()=>reject(transaction.error);transaction.onabort=()=>reject(transaction.error);});},
  async snapshot(record){const direct=await this.get('records',historyKey(record));if(direct)return direct;const db=await this.open();return new Promise((resolve,reject)=>{const request=db.transaction('records').objectStore('records').index('taskId').getAll(record.id);request.onsuccess=()=>resolve(request.result.find(s=>(!record.serverId||!s.record.serverId||record.serverId===s.record.serverId)&&(!record.historyId||!s.record.historyId||record.historyId===s.record.historyId)));request.onerror=()=>reject(request.error);});}
};
function historyKey(record){return `${record.serverId||record.historyId||record.execution||'local'}:${record.id}`;}
function mergeHistory(records){
  for(const item of records){if(!item||!/^[a-f0-9]{32}$/.test(item.id)||!Array.isArray(item.ratio)||typeof item.fileName!=='string')continue;
    const index=state.records.findIndex(r=>r.id===item.id&&(!r.serverId||!item.serverId||r.serverId===item.serverId)&&(!r.historyId||!item.historyId||r.historyId===item.historyId));
    if(index<0)state.records.push({...item});else state.records[index]={...item,...state.records[index],historyId:item.historyId||state.records[index].historyId,sourceAvailable:item.sourceAvailable??state.records[index].sourceAvailable};
  }
  state.records.sort((a,b)=>(b.created||'').localeCompare(a.created||''));state.records=state.records.slice(0,100);
}
async function refreshLocalHistory(){
  if(!deployment.local_history){renderHistory();return;}
  try{const listing=await api('/api/v1/history');deployment.local_history_id=listing.local_history_id;mergeHistory(listing.records);persist();renderHistory();}catch{ /* Browser records remain available when the local service is stopped. */ }
}
async function saveHistorySource(file,upload,origin,strict=false){
  if(strict&&upload.sha256){const digest=await crypto.subtle.digest('SHA-256',await file.arrayBuffer());const sha=Array.from(new Uint8Array(digest),n=>n.toString(16).padStart(2,'0')).join('');if(sha!==upload.sha256)throw Object.assign(new Error('Source differs'),{code:'source_changed'});}
  let saved=false;
  if(deployment.local_history&&origin&&/^[a-f0-9]{64}$/.test(origin)){
    try{await api(`/api/v1/history/${origin}/uploads?upload_id=${encodeURIComponent(upload.upload_id)}&filename=${encodeURIComponent(file.name)}${upload.sha256?'&sha256='+upload.sha256:''}`,{method:'POST',headers:{'Content-Type':'application/octet-stream'},body:file});saved=true;}
    catch(error){if(strict)throw error;message('本机原视频存档未完成；预测可以继续，但离线导出前需要重新关联原视频。');}
  }
  try{await historyCache.put('sources',`${origin}:${upload.upload_id}`,file);}catch{}
  return saved;
}
async function cacheHistory(record,task,plan,epoch){
  if(!record||!task?.result)return;
  const copy={...record};let stored=false;
  try{const previous=await historyCache.snapshot(copy);await historyCache.put('records',historyKey(copy),{record:copy,task,plan:plan||previous?.plan});stored=true;}catch{}
  if(deployment.local_history){
    const origin=copy.historyId||copy.serverId||deployment.local_history_id;
    try{const response=await post(`/api/v1/history/${origin}/snapshot`,{api_version:'1',task,filename:copy.fileName,...(plan?{preview:plan}:{})});copy.historyId=response.history_id;copy.sourceAvailable=response.source_available;stored=true;}catch{}
  }
  if(epoch===state.epoch&&state.record?.id===copy.id){if(copy.historyId)state.record.historyId=copy.historyId;state.record.cached=stored;state.record.sourceAvailable=copy.sourceAvailable;saveRecord();renderHistoryDetail();}
}
function connectHistoryBlob(blob){if(state.url)URL.revokeObjectURL(state.url);state.url=URL.createObjectURL(blob);$('video').src=state.url;$('video').hidden=false;$('empty-state').hidden=true;$('video-caption').hidden=false;$('video-name').textContent=state.record.fileName;}
async function cacheHistoryVideo(url,record,task,epoch){
  if(!record||!task)return;const origin=record.historyId||record.serverId||record.execution,key=`${origin}:${task.video_id}`;
  try{let blob=await historyCache.get('sources',key);if(!blob){const response=await fetch(url,{signal:AbortSignal.timeout(150000)});if(!response.ok)return;blob=await response.blob();if(blob.size>512*1024*1024)return;await historyCache.put('sources',key,blob);}
    let disk=record.sourceAvailable;
    if(deployment.local_history&&!disk&&!record.sample)disk=await saveHistorySource(new File([blob],record.fileName,{type:blob.type}),{upload_id:task.video_id,sha256:epoch===state.epoch?state.plan?.source_sha256:undefined},origin);
    if(epoch===state.epoch&&state.record?.id===record.id){state.record.sourceCached=true;if(disk)state.record.sourceAvailable=true;saveRecord();}
  }catch{}
}
async function restoreLocalHistory(record,epoch){
  state.archiveActive=true;let snapshot;
  try{snapshot=await historyCache.snapshot(record);}catch{}
  if(record.historyId&&deployment.local_history){
    state.historyId=record.historyId;
    try{const task=await api(`/api/v1/tasks/${record.id}`);if(epoch!==state.epoch)return;handleTask(task);await loadPlan(epoch);if(!state.plan&&snapshot?.plan){state.plan=snapshot.plan;state.cropMap=new Map(state.plan.frame_crops.map(f=>[f.frame,f.crop]));renderPlan();drawCrop();}await restoreHistoryArtifact(record,epoch);if(record.exportId&&record.exportLocation==='history'){try{handleExport(await api(`/api/v1/exports/${record.exportId}`));}catch{}}return;}catch{state.historyId=null;}
  }
  if(epoch!==state.epoch)return;
  if(snapshot?.task?.result){
    handleTask(snapshot.task);state.plan=snapshot.plan||null;state.cropMap=new Map((state.plan?.frame_crops||[]).map(f=>[f.frame,f.crop]));
    for(const origin of [record.historyId,record.serverId,record.execution]){try{const source=await historyCache.get('sources',`${origin}:${snapshot.task.video_id}`);if(source){connectHistoryBlob(source);break;}}catch{}}
    renderPlan();renderControls();drawCrop();await restoreHistoryArtifact(record,epoch);
    $('task-state').textContent=state.task.mock?'演示已完成 · 本机保存的演示结果':'已打开本机保存的预测结果';
  }else{
    state.metadataOnly=true;$('task-state').textContent=record.historyId?'已打开历史记录 · 本机存档暂不可读':'已打开历史记录 · 本机尚无预测存档';
    message(record.historyId?'本机存档暂不可读取，请启动统一入口并检查存档目录；也可导入已下载的 JSONL 恢复。':'此记录只保存了任务信息。可导入以前下载的 JSONL 并关联原视频，或在原服务器恢复后取回结果。');
  }
  renderHistoryDetail();
}
function renderHistoryDetail(){
  $('history-detail').hidden=!state.record||(!state.archiveActive&&!state.record.cached);
  $('history-result-download').disabled=!state.task?.result||state.busy;
  $('history-import-result').disabled=$('history-relink-source').disabled=state.busy;
  const source=$('video').getAttribute('src');$('history-source-download').hidden=!source;
  if(source){$('history-source-download').href=source;$('history-source-download').download=state.record?.fileName||'source.mp4';}
  $('history-note').textContent=state.metadataOnly?'已保留文件名、画幅和任务信息。缺少预测数据时，不能从任务编号重建高光；可导入已保存结果继续。':basicMock()?'这是一条空演示结果，没有真实高光。原视频和原预测 JSONL 可以下载。':state.archiveActive?'正在使用本机已保存结果，无需连接预测服务器。修改后生成 MP4 使用本机 CPU 导出服务。':'预测结果已保存在本机，可从任务记录返回查看。';
}
function historyDownload(blob,filename,label,auto=true){
  if(state.downloadUrl)URL.revokeObjectURL(state.downloadUrl);state.downloadUrl=URL.createObjectURL(blob);
  const link=$('download');link.href=state.downloadUrl;link.download=filename;link.hidden=false;link.textContent='↓ '+label;
  if(auto)link.click();
}
async function exportHistoryJsonl(original=false){
  if(!state.task?.result){message('这条记录没有保存预测数据，请先导入已保存的 JSONL。');return;}
  if(state.dirty&&!original){if(!state.historyId){message('请先启动本机入口并关联原视频，再应用新的片段调整。');return;}if(!await applyEdits())return;}
  const result=original||!state.plan?state.task.result:{...state.task.result,predictions:state.plan.frame_crops.map(f=>({frame:f.frame,bboxes:f.crop.slice(0,3)}))};
  const blob=new Blob([JSON.stringify(result)+'\n'],{type:'application/x-ndjson'}),filename=(state.record.fileName||'history').replace(/\.[^.]+$/,'')+(original?'-原预测':'-已选片段')+'.jsonl';
  historyDownload(blob,filename,'下载 JSONL');
}
async function cacheHistoryArtifact(item,record,epoch){
  if(!record||item.status!=='succeeded'||!item.artifact)return;
  const url=safePath(item.artifact.url),key=historyKey(record)+':'+item.export_id;
  try{const response=await fetch(url,{signal:AbortSignal.timeout(150000)});if(!response.ok)return;const blob=await response.blob();if(blob.size!==item.artifact.size_bytes)return;
    const filename=record.exportContext?.filename||`highlight-${item.export_id.slice(0,8)}.${item.format}`;await historyCache.put('artifacts',key,{blob,filename,format:item.format});
    if(epoch===state.epoch&&state.record?.id===record.id){state.record.cachedExport={key,filename,format:item.format};saveRecord();}
  }catch{}
}
async function restoreHistoryArtifact(record,epoch){
  const keys=[record.cachedExport?.key,...(record.exportId?[historyKey(record)+':'+record.exportId,(record.serverId||record.execution)+':'+record.id+':'+record.exportId]:[])].filter(Boolean);
  for(const key of keys){try{const saved=await historyCache.get('artifacts',key);if(saved&&epoch===state.epoch){historyDownload(saved.blob,saved.filename,'下载已保存成片',false);return;}}catch{}}
}
async function importHistoryResult(file){
  if(!file||!state.record)return;
  state.busy=true;renderControls();
  try{
    const lines=(await file.text()).split(/\r?\n/).filter(line=>line.trim());if(lines.length!==1)throw new Error('请选择本项目导出的单条视频完整 JSONL。');
    const result=JSON.parse(lines[0]);if(result.api_version!=='1'||!Array.isArray(result.predictions)||typeof result.mock!=='boolean'||!Array.isArray(result.target_ratio)||!result.engine||!result.video_id)throw new Error('请选择完整的 v1 预测结果。');
    if(state.record.uploadId&&state.record.uploadId!==result.video_id)throw new Error('此 JSONL 的视频标识与当前记录不同，请从任务记录页新建导入。');
    const task={api_version:'1',task_id:state.record.id,video_id:result.video_id,target_ratio:result.target_ratio,status:'succeeded',progress:{stage:'completed',percent:100},engine:result.engine,mock:result.mock,created_at:state.record.created||new Date().toISOString(),updated_at:new Date().toISOString(),result,error:null};
    const destination=state.record.historyId||state.record.serverId||deployment.local_history_id;
    if(deployment.local_history)await post(`/api/v1/history/${destination}/snapshot`,{api_version:'1',task,filename:state.record.fileName});
    state.record.uploadId=result.video_id;state.record.ratio=result.target_ratio;state.ratio=result.target_ratio;state.archiveActive=true;state.metadataOnly=false;
    state.historyId=state.record.historyId||state.record.serverId||deployment.local_history_id||null;state.record.historyId=state.historyId;
    handleTask(task);await cacheHistory(state.record,task,null,state.epoch);clearMessage();renderPlan();renderControls();
    $('task-state').textContent='已导入保存的预测结果，请关联原视频以预览和生成 MP4';
  }catch(error){message(error.message||'历史结果无法读取。');}finally{state.busy=false;renderControls();}
}
async function relinkHistorySource(file){
  if(!file||!state.record)return;
  if(!state.task?.result){message('请先导入已保存的 JSONL 预测结果。');return;}
  state.busy=true;renderControls();
  try{
    const origin=state.record.historyId||state.record.serverId||deployment.local_history_id||state.record.execution;
    await saveHistorySource(file,{upload_id:state.task.video_id,sha256:state.plan?.source_sha256},origin,true);
    state.record.fileName=file.name;connectHistoryBlob(file);
    let previewLoaded=false;
    if(deployment.local_history){state.historyId=origin;state.record.historyId=origin;await cacheHistory(state.record,state.task,null,state.epoch);previewLoaded=await loadPlan(state.epoch);}
    saveRecord();if(previewLoaded){clearMessage();$('task-state').textContent=basicMock()?'演示已完成 · 已关联原视频':'已关联原视频 · 可预览并生成 MP4';}
  }catch(error){message(describe(error));}finally{state.busy=false;renderControls();}
}
$('history-refresh').onclick=refreshLocalHistory;
$('history-import-result').onclick=()=>{$('history-result-file').value='';$('history-result-file').click();};
$('history-relink-source').onclick=()=>{$('history-source-file').value='';$('history-source-file').click();};
$('history-result-file').onchange=event=>importHistoryResult(event.target.files[0]);
$('history-source-file').onchange=event=>relinkHistorySource(event.target.files[0]);
$('history-result-download').onclick=()=>exportHistoryJsonl(true);
$('history-record-download').onclick=()=>historyDownload(new Blob([JSON.stringify(state.record,null,2)],{type:'application/json'}),(state.record.fileName||'history')+'-记录.json','下载记录信息');
$('history-import-new').onclick=()=>{reset();state.archiveActive=true;state.metadataOnly=true;state.record={id:uid().replaceAll('-',''),fileName:'导入的历史视频.mp4',execution:'local',ratio:[16,9],created:new Date().toISOString(),status:'succeeded'};view('editor');renderControls();$('history-result-file').click();};

async function init(){
  try{deployment=await api('/api/v1/deployment',{signal:AbortSignal.timeout(5000)});}catch{}
  let saved=null;
  try{
    saved=JSON.parse(localStorage.getItem(STORE)||'null');
    if(saved?.records)mergeHistory(saved.records);
    for(const key of Object.keys(localStorage).filter(key=>key.startsWith('highlight.studio.workspace.v1'))){
      const legacy=JSON.parse(localStorage.getItem(key)||'null');
      if(!legacy?.records)continue;
      for(const r of legacy.records)if(r.execution==='cloud'&&!r.serverId&&deployment.server_id)r.serverId=deployment.legacy_server_id||deployment.server_id;
      mergeHistory(legacy.records);
      if(!saved&&key===`highlight.studio.workspace.v1${remoteService()?'.remote.'+(deployment.mode==='real'?'real':'mock'):''}`)saved=legacy;
    }
  }catch{message('部分浏览器记录读取失败；已有本机存档仍可打开。');}
  renderHistory();await checkService();await loadRemoteSettings();await loadSample();await refreshLocalHistory();
  const active=state.records.find(r=>saved?.activeKey?historyKey(r)===saved.activeKey:r.id===saved?.activeId);
  if(saved?.pending&&!recordAvailable(saved.pending)){message(errors.configuration_changed);}
  else if(saved?.pending){execution=saved.pending.execution||'debug';state.pending=saved.pending;state.sample=saved.pending.sample&&sampleInfo?.sample?.sample_id===saved.pending.sampleId?sampleInfo.sample:null;state.ratio=saved.pending.ratio;$('file-summary').textContent=saved.pending.fileName;$('task-state').textContent='有待确认的创建请求，点击重试继续。';renderControls();}
  else if(active)await restore(active);
  if('requestVideoFrameCallback'in $('video'))$('video').requestVideoFrameCallback(videoFrame);
}
init();
