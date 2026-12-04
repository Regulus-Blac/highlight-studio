/* Fixed demo, real ten-second wait and CPU exports; no GPU or inference calls. */
const assert=require('node:assert/strict'),fs=require('node:fs');
const {spawn,spawnSync}=require('node:child_process');
const {chromium}=require(process.env.PLAYWRIGHT_MODULE||'playwright');
const {expect}=require(process.env.PLAYWRIGHT_MODULE?`${process.env.PLAYWRIGHT_MODULE}/test`:'@playwright/test');
const python=process.env.PYTHON_BIN||'python';
const fixture=`
import tempfile,threading,sys
from pathlib import Path
from scripts.start_demo import RemoteConnection,load_profile,make_server
from scripts.prepare_demo_sample import prepare
from services.demo_sample import DemoSampleService
with tempfile.TemporaryDirectory() as directory:
    root=Path(directory);prepare(root/'assets')
    connection=RemoteConnection(load_profile())
    def offline(*args):raise RuntimeError('No remote inference in this fixture')
    connection._start_process=offline
    server=make_server({**load_profile(),'local_port':0},connection,runtime=root/'local')
    server.demo_sample.close();server.demo_sample=DemoSampleService(root/'local/demo-sample',root/'assets')
    server.RequestHandlerClass.log_message=lambda *args:None
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    print(server.server_port,flush=True)
    try:sys.stdin.readline()
    finally:connection.close();server.shutdown();server.server_close();thread.join(3)
`;
function inspect(path){
 const probe=spawnSync(python,['-c','import json,sys;from services.media.probe import probe;print(json.dumps(probe(sys.argv[1])))',path],{encoding:'utf8'});
 assert.equal(probe.status,0,probe.stderr);return JSON.parse(probe.stdout);
}
(async()=>{
 const child=spawn(python,['-u','-c',fixture],{stdio:['pipe','pipe','pipe']});let stderr='',browser;
 child.stderr.on('data',chunk=>stderr=(stderr+chunk).slice(-12000));
 try{
  const port=await new Promise((resolve,reject)=>{let data='';const timer=setTimeout(()=>reject(new Error(stderr)),20000);child.on('error',reject);child.stdout.on('data',chunk=>{data+=chunk;if(data.includes('\n')){clearTimeout(timer);resolve(Number(data.trim()));}});});
  browser=await chromium.launch({channel:process.env.BROWSER_CHANNEL||'msedge',headless:true});
  const context=await browser.newContext({viewport:{width:1440,height:1050},acceptDownloads:true}),page=await context.newPage(),errors=[],requests=[];
  page.on('pageerror',error=>errors.push(error.message));page.on('request',request=>requests.push({method:request.method(),path:new URL(request.url()).pathname}));
  // Advertise a ready cloud model to prove the sample still bypasses it.
  await page.route('**/remote/*/api/v1/model',route=>route.fulfill({json:{api_version:'1',engine:'ready-cloud-fixture',mock:false,available:true,prediction_api_version:'1'}}));
  await page.route('**/remote/*/ready',route=>route.fulfill({json:{ready:true,engine:'ready-cloud-fixture',mock:false}}));
  await page.goto(`http://127.0.0.1:${port}`);
  await expect(page.locator('#cloud-availability')).toHaveText('可以使用');
  await expect(page.locator('#choose-sample')).toBeEnabled();
  fs.mkdirSync('runtime/default-sample-check',{recursive:true});
  for(const width of [1440,390]){
   await page.setViewportSize({width,height:1050});await page.locator('#choose-sample').scrollIntoViewIfNeeded();
   assert(await page.locator('#choose-sample').isVisible());assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
   const bounds=await page.locator('#choose-sample').boundingBox(),stage=await page.locator('#dropzone').boundingBox();
   assert(bounds.y>=stage.y&&bounds.y+bounds.height<=stage.y+stage.height,'Sample choice must fit inside the video selection area');
   await page.screenshot({path:`runtime/default-sample-check/select-${width}.png`,fullPage:true});
  }
  await page.setViewportSize({width:1440,height:1050});
  const ordinaryCopy=async()=>assert(!/示例|演示|模拟|预设/.test(await page.locator('body').innerText()),'Preset uses ordinary user-facing copy');
  await page.locator('#choose-sample').click();await expect(page.locator('#service-label')).toHaveText('服务已连接');
  await expect(page.locator('#mode-notice')).toBeHidden();await expect(page.locator('#start-analysis')).toHaveText('✦ 开始分析');
  await ordinaryCopy();
  assert.equal(await page.locator('#file-input').evaluate(input=>input.files.length),0);
  await page.waitForFunction(()=>document.getElementById('video').readyState>=1);
  const started=Date.now();await page.locator('#start-analysis').click();
  await expect(page.locator('#task-state')).toContainText('正在分析视频',{timeout:4000});
  await page.reload();await expect(page.locator('#task-state')).toContainText('正在分析视频');await ordinaryCopy();
  assert.equal(await page.locator('.segment-row').count(),0,'Results cannot appear before the preset wait finishes');
  await expect(page.locator('#task-state')).toHaveText('高光分析完成',{timeout:16000});await ordinaryCopy();
  const elapsed=Date.now()-started;assert(elapsed>=9500&&elapsed<18000,`Expected about ten seconds, got ${elapsed}ms`);
  await expect(page.locator('.segment-row')).toHaveCount(3);
  assert(!requests.some(r=>r.method==='POST'&&(/\/remote\/.*\/api\/v1\/(tasks|uploads|exports)/.test(r.path)||r.path==='/api/v1/uploads'||r.path==='/demo/api/v1/uploads')),'Preset must never upload or create an inference task');
  assert(!requests.some(r=>r.method==='POST'&&/\/history\/.*\/uploads$/.test(r.path)),'Preset source is already on disk and needs no browser upload');
  console.log(`PASS default sample without user upload/model, three fixed clips after ${elapsed}ms, refresh resumes the same task`);

  await page.locator('.segment-enabled').nth(1).uncheck();
  await page.locator('.segment-row').first().locator('[data-field=start_frame]').fill('1.2');
  await page.locator('#apply-edits').click();await expect(page.locator('#export-duration')).toHaveText('3.60 秒');
  await page.waitForFunction(()=>!state.busy&&!state.dirty&&state.plan.segments[0].start_frame===36);
  await page.getByRole('button',{name:'预览片段 1',exact:true}).click();
  await page.waitForFunction(()=>!document.getElementById('video').seeking&&document.getElementById('video').readyState>=2);
  await page.locator('#crop-view').click();await page.locator('#play-toggle').click();
  try{await page.waitForFunction(()=>{const v=document.getElementById('video');return v.paused&&v.currentTime>2.6;},null,{timeout:5000});}
  catch(error){console.error(await page.evaluate(()=>{const v=document.getElementById('video');return{time:v.currentTime,paused:v.paused,seeking:v.seeking,ready:v.readyState,error:v.error?.message,source:v.src,segment:state.previewSegment,message:document.getElementById('message-text').textContent};}));throw error;}
  await expect(page.locator('#crop-canvas')).toBeVisible();
  await page.locator('#export-format').selectOption('jsonl');
  const singleEvent=page.waitForEvent('download');await page.locator('.segment-export').first().click();const single=await singleEvent;
  assert(single.suggestedFilename().endsWith('.mp4'));const singleInfo=inspect(await single.path());assert.equal(singleInfo.frame_count,48);assert(singleInfo.has_audio);
  await page.locator('#export-format').selectOption('mp4');
  const concatEvent=page.waitForEvent('download');await page.locator('#export-button').click();const concat=await concatEvent;
  const concatInfo=inspect(await concat.path());assert.equal(concatInfo.frame_count,108);assert(concatInfo.has_audio);
  await page.locator('#export-format').selectOption('jsonl');
  const jsonEvent=page.waitForEvent('download');await page.locator('#export-button').click();const jsonl=await jsonEvent;
  const result=JSON.parse(fs.readFileSync(await jsonl.path(),'utf8'));assert(result.mock);assert.equal(result.engine,'preset-demo-v1');assert.equal(result.predictions.length,108);
  console.log('PASS edited sample supports cropped playback, independent MP4, selected-clip concatenation, original audio and explicitly mock JSONL');
  await page.reload();await expect(page.locator('.segment-row')).toHaveCount(3);await expect(page.locator('#export-duration')).toHaveText('3.60 秒');
  await expect(page.locator('#task-state')).toHaveText('高光分析完成');await ordinaryCopy();
  await page.locator('[data-view=settings]').click();await expect(page.locator('#settings-mode')).toHaveText('本机处理');await ordinaryCopy();
  await page.locator('[data-view=history]').click();await expect(page.locator('.history-card')).toHaveCount(1);await expect(page.locator('#history-title')).toHaveText('video.mp4');await ordinaryCopy();
  await page.locator('[data-view=editor]').click();
  for(const width of [1440,390]){await page.setViewportSize({width,height:1050});await page.evaluate(()=>{document.activeElement.blur();scrollTo(0,0);});assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));await page.screenshot({path:`runtime/default-sample-check/result-${width}.png`,fullPage:true});}
  await page.waitForFunction(()=>state.record.sourceCached);
  await page.route('**/*',route=>/^\/(api|demo|remote|history|sample)\//.test(new URL(route.request().url()).pathname)?route.abort():route.continue());
  await page.reload();await expect(page.locator('#task-state')).toHaveText('已打开历史任务');await expect(page.locator('#video')).toHaveAttribute('src',/^blob:/);await ordinaryCopy();
  assert.deepEqual(errors,[]);console.log('PASS ordinary copy for processing, settings, exports, history and offline reload, with preserved preset data');
  await context.close();
 }catch(error){console.error(stderr);throw error;}
 finally{if(browser)await browser.close();child.stdin.end('\n');if(child.exitCode===null)await new Promise(resolve=>{const timer=setTimeout(()=>{child.kill();resolve();},7000);child.once('exit',()=>{clearTimeout(timer);resolve();});});}
})().catch(error=>{console.error(error);process.exitCode=1;});
