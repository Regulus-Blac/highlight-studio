/* Real local persistence/rendering, then block every API to test browser-only history. */
const assert=require('node:assert/strict'),fs=require('node:fs');
const {spawn}=require('node:child_process');
const {chromium}=require(process.env.PLAYWRIGHT_MODULE||'playwright');
const {expect}=require(process.env.PLAYWRIGHT_MODULE?`${process.env.PLAYWRIGHT_MODULE}/test`:'@playwright/test');
const fixture=`
import tempfile,subprocess,threading,json,sys
from pathlib import Path
from scripts.start_demo import RemoteConnection,load_profile,make_server
from services.media.probe import binary
with tempfile.TemporaryDirectory() as directory:
    root=Path(directory);source=root/'fixture.mp4'
    subprocess.run([binary('ffmpeg'),'-v','error','-f','lavfi','-i','testsrc2=size=320x180:rate=10:duration=2','-c:v','libx264','-threads','1','-pix_fmt','yuv420p',str(source)],check=True)
    profile=load_profile();connection=RemoteConnection(profile)
    server=make_server({**profile,'local_port':0},connection,runtime=root/'local')
    upload=server.store.add_upload('3'*32,'本机旧视频.mp4',source,len(source.read_bytes()),__import__('hashlib').sha256(source.read_bytes()).hexdigest())
    task,_=server.store.create_task({'api_version':'1','upload_id':upload['upload_id'],'target_ratio':[16,9]},server.adapter)
    worker=threading.Thread(target=server.serve_forever,daemon=True);worker.start()
    try:
        print(json.dumps({'base':f'http://127.0.0.1:{server.server_port}','source':str(source),'taskId':task['task_id']}),flush=True)
        sys.stdin.readline()
    finally:
        connection.close();server.shutdown();server.server_close();worker.join(3)
`;
(async()=>{
 const child=spawn(process.env.PYTHON_BIN||'python',['-u','-c',fixture],{stdio:['pipe','pipe','pipe']});let browser,stderr='';child.stderr.on('data',chunk=>stderr=(stderr+chunk).slice(-12000));
 try{
  const info=await new Promise((resolve,reject)=>{let data='';const timer=setTimeout(()=>reject(new Error(stderr)),15000);child.on('error',reject);child.stdout.on('data',chunk=>{data+=chunk;if(data.includes('\n')){clearTimeout(timer);resolve(JSON.parse(data.split('\n')[0]));}});});
  browser=await chromium.launch({channel:process.env.BROWSER_CHANNEL||'msedge',headless:true});
  const context=await browser.newContext({viewport:{width:1440,height:1050},acceptDownloads:true}),page=await context.newPage(),errors=[];
  page.on('pageerror',error=>errors.push(error.message));
  await context.addInitScript(({taskId})=>{
   if(localStorage.getItem('legacy-seeded'))return;localStorage.setItem('legacy-seeded','1');
   localStorage.setItem('highlight.studio.workspace.v1.remote.mock',JSON.stringify({records:[{id:taskId,uploadId:'3'.repeat(32),fileName:'本机旧视频.mp4',ratio:[16,9],execution:'debug',status:'succeeded',created:'2026-11-27T00:00:00Z'}]}));
   localStorage.setItem('highlight.studio.workspace.v1.remote.real',JSON.stringify({records:[{id:'b'.repeat(32),uploadId:'c'.repeat(32),serverId:'d'.repeat(64),fileName:'仅剩任务信息.mp4',ratio:[16,9],execution:'cloud',status:'succeeded',created:'2026-11-26T00:00:00Z'}]}));
  },info);
  await page.goto(info.base);await page.locator('[data-view=history]').click();await expect(page.locator('.history-card')).toHaveCount(2);
  await page.getByRole('button',{name:/本机旧视频/}).click();await expect(page.locator('#task-state')).toContainText('演示已完成');
  await expect(page.locator('#history-source-download')).toBeVisible();await expect(page.locator('#history-result-download')).toBeEnabled();
  const rawDownload=page.waitForEvent('download');await page.locator('#history-result-download').click();const raw=await rawDownload;
  const empty=JSON.parse(fs.readFileSync(await raw.path(),'utf8'));assert.equal(empty.mock,true);assert.deepEqual(empty.predictions,[]);
  assert(await page.evaluate(()=>!!localStorage.getItem('highlight.studio.workspace.v1.remote.mock')),'Migration must preserve old storage');
  console.log('PASS old namespace migration and original local video/empty prediction access without GPU');

  const source=fs.readFileSync(info.source),origin='e'.repeat(64),taskId='1'.repeat(32),videoId='2'.repeat(32);
  const result={api_version:'1',video_id:videoId,target_ratio:[16,9],engine:'saved-result-fixture',mock:false,predictions:[2,3,4,5,12,13,14,15].map(frame=>({frame,bboxes:[0,0,160]}))};
  const task={api_version:'1',task_id:taskId,video_id:videoId,target_ratio:[16,9],engine:result.engine,mock:false,status:'succeeded',progress:{stage:'completed',percent:100},result,error:null,created_at:'2026-12-03T00:00:00Z',updated_at:'2026-12-03T00:00:00Z'};
  const upload=await page.request.post(`${info.base}/api/v1/history/${origin}/uploads?upload_id=${videoId}&filename=历史高光.mp4`,{data:source,headers:{'Content-Type':'application/octet-stream'}});assert.equal(upload.status(),201);
  const saved=await page.request.post(`${info.base}/api/v1/history/${origin}/snapshot`,{data:{api_version:'1',filename:'历史高光.mp4',task}});assert.equal(saved.status(),200);
  await page.locator('[data-view=history]').click();await page.locator('#history-refresh').click();await page.getByRole('button',{name:/历史高光.mp4/}).click();
  await expect(page.locator('.segment-row')).toHaveCount(2);await expect(page.locator('#service-label')).toHaveText('本机历史记录');
  await page.waitForFunction(()=>state.record.sourceCached);
  const mp4Download=page.waitForEvent('download');await page.locator('#export-button').click();const mp4=await mp4Download;
  const mp4Bytes=fs.readFileSync(await mp4.path());assert(mp4Bytes.includes(Buffer.from('ftyp')));await page.waitForFunction(()=>!!state.record.cachedExport);
  await page.locator('#export-format').selectOption('jsonl');
  const singleDownload=page.waitForEvent('download');await page.locator('.segment-export').first().click();const single=await singleDownload;
  assert(single.suggestedFilename().endsWith('.mp4'),'A single clip is always MP4 even when JSONL is selected');
  assert(fs.readFileSync(await single.path()).includes(Buffer.from('ftyp')));
  // Keep the concatenated export as the cached download used below.
  await page.locator('#export-format').selectOption('mp4');
  const concatenatedDownload=page.waitForEvent('download');await page.locator('#export-button').click();const concatenated=await concatenatedDownload;
  assert.deepEqual(fs.readFileSync(await concatenated.path()),mp4Bytes);
  await page.waitForFunction(()=>state.record.cachedExport?.key.endsWith(state.record.exportId));
  console.log('PASS restored real-format result produces an actual MP4 with no inference model');

  await page.route('**/*',route=>{const path=new URL(route.request().url()).pathname;return /^\/(api|demo|remote|history)\//.test(path)?route.abort():route.continue();});
  await page.reload();await expect(page.locator('#task-state')).toContainText('已打开本机保存的预测结果');
  await expect(page.locator('#video')).toHaveAttribute('src',/^blob:/);await page.waitForFunction(()=>document.getElementById('video').readyState>=1);
  await expect(page.locator('#download')).toBeVisible();const cachedDownload=page.waitForEvent('download');await page.locator('#download').click();const cached=await cachedDownload;
  assert.deepEqual(fs.readFileSync(await cached.path()),mp4Bytes,'Cached MP4 bytes must match the original render');
  await page.locator('#export-format').selectOption('jsonl');const jsonlDownload=page.waitForEvent('download');await page.locator('#export-button').click();const jsonl=await jsonlDownload;
  const offline=JSON.parse(fs.readFileSync(await jsonl.path(),'utf8'));assert.equal(offline.mock,false);assert.equal(offline.engine,result.engine);assert.equal(offline.predictions.length,8);
  console.log('PASS every API blocked: browser-cached video, MP4 re-download and JSONL export');

  await page.locator('[data-view=history]').click();await page.getByRole('button',{name:/仅剩任务信息/}).click();
  await expect(page.locator('#task-state')).toContainText('已打开历史记录');await expect(page.locator('#history-import-result')).toBeEnabled();await expect(page.locator('#history-result-download')).toBeDisabled();
  await page.unroute('**/*');await page.locator('#refresh-service').click();
  await page.locator('#history-result-file').setInputFiles({name:'saved-result.jsonl',mimeType:'application/x-ndjson',buffer:Buffer.from(JSON.stringify({...result,video_id:'c'.repeat(32)})+'\n')});
  await expect(page.locator('#task-state')).toContainText('已导入保存的预测结果');
  await page.locator('#history-source-file').setInputFiles(info.source);await expect(page.locator('.segment-row')).toHaveCount(2);await page.waitForFunction(()=>!state.busy);
  await page.locator('#export-format').selectOption('mp4');const recoveredDownload=page.waitForEvent('download');await page.locator('#export-button').click();await recoveredDownload;
  await page.locator('#history-source-file').setInputFiles({name:'wrong.mp4',mimeType:'video/mp4',buffer:Buffer.from('wrong source')});
  await expect(page.locator('#message-text')).toContainText('不一致');await page.waitForFunction(()=>!state.busy);
  console.log('PASS metadata-only record recovers from saved JSONL plus original video, with source hash protection');
  fs.mkdirSync('runtime/history-fix',{recursive:true});
  await page.locator('#dismiss-message').click();
  for(const width of [1440,390]){await page.setViewportSize({width,height:1050});await page.evaluate(()=>{document.activeElement.blur();scrollTo(0,0);});assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));if(width===390)assert((await page.locator('#history-result-download').boundingBox()).width>=130,'History actions must stay readable on mobile');await page.screenshot({path:`runtime/history-fix/history-${width}.png`,fullPage:true});}
  assert.deepEqual(errors,[]);console.log('PASS metadata-only records stay readable with honest recovery prompts, desktop/mobile fit');
  await context.close();
 }catch(error){console.error(stderr.slice(-5000));throw error;}
 finally{if(browser)await browser.close();child.stdin.end('\n');if(child.exitCode===null)await new Promise(resolve=>{const timer=setTimeout(()=>{child.kill();resolve();},7000);child.once('exit',()=>{clearTimeout(timer);resolve();});});}
})().catch(error=>{console.error(error);process.exitCode=1;});
