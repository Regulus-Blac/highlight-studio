/* Actual local gateway + password SSH fixture. No cloud account or model execution. */
const assert=require('node:assert/strict');
const fs=require('node:fs');
const {spawn}=require('node:child_process');
const {chromium}=require(process.env.PLAYWRIGHT_MODULE||'playwright');
const {expect}=require(process.env.PLAYWRIGHT_MODULE?`${process.env.PLAYWRIGHT_MODULE}/test`:'@playwright/test');
const fixture=`
import json, tempfile, threading, sys
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from unittest.mock import patch
from scripts.remote_settings import PasswordProcess
from tests.test_remote_config import ssh_fixture, configured_gateway
class Upstream(BaseHTTPRequestHandler):
    def do_GET(self):
        data={'ready':True,'mock':False,'engine':'fixture-remote'} if self.path=='/ready' else {'api_version':'1','available':True,'mock':False,'engine':'fixture-remote','prediction_api_version':'1'}
        body=json.dumps(data).encode()
        self.send_response(200);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
    def log_message(self,*args):pass
upstream=ThreadingHTTPServer(('127.0.0.1',0),Upstream)
worker=threading.Thread(target=upstream.serve_forever,daemon=True);worker.start()
try:
    with tempfile.TemporaryDirectory() as directory, ssh_fixture(upstream.server_port) as (port,_,_), configured_gateway(directory) as (base,connection):
        factory=lambda profile,password,command,fingerprint:PasswordProcess(profile,password,command,fingerprint,known_hosts=Path(directory)/'known_hosts')
        with patch('scripts.start_demo.PasswordProcess',side_effect=factory):
            print(json.dumps({'base':base,'ssh_port':port,'config_file':str(Path(directory)/'connection.json')}),flush=True)
            sys.stdin.readline()
finally:
    upstream.shutdown();upstream.server_close();worker.join(3)
`;

(async()=>{
 const server=spawn(process.env.PYTHON_BIN||'python',['-u','-c',fixture],{stdio:['pipe','pipe','pipe']});
 let stderr='',browser;server.stderr.on('data',chunk=>stderr=(stderr+chunk).slice(-14000));
 try{
  const info=await new Promise((resolve,reject)=>{
   let output='';const timer=setTimeout(()=>reject(new Error('Fixture startup failed: '+stderr)),15000);
   server.on('error',error=>{clearTimeout(timer);reject(error);});
   server.once('exit',code=>{clearTimeout(timer);reject(new Error(`Fixture exited ${code}: ${stderr}`));});
   server.stdout.on('data',chunk=>{output+=chunk;if(output.includes('\n')){clearTimeout(timer);resolve(JSON.parse(output.split('\n')[0]));}});
  });
  browser=await chromium.launch({channel:process.env.BROWSER_CHANNEL||'msedge',headless:true});
  const context=await browser.newContext({viewport:{width:1440,height:1100}}),page=await context.newPage(),errors=[],posts=[];
  page.on('pageerror',error=>errors.push(error.message));
  page.on('request',r=>{if(r.method()==='POST'&&new URL(r.url()).pathname==='/api/v1/remote-config')posts.push(r.postDataJSON());});
  page.on('dialog',dialog=>dialog.accept());
  await page.goto(info.base);await page.locator('[data-view=settings]').click();
  await expect(page.locator('#remote-config-form')).toBeVisible();
  await page.locator('#remote-host').fill('127.0.0.1');await page.locator('#remote-port').fill(String(info.ssh_port));await page.locator('#remote-user').fill('fixture');
  await page.locator('#remote-auth').selectOption('password');await page.locator('#remote-password').fill('fixture-password');
  await page.locator('.remote-advanced summary').click();await page.locator('#remote-root').fill('/fixture/project');await page.locator('#remote-python').fill('/fixture/python');
  await page.locator('#remote-save').click();
  await expect(page.locator('#remote-host-trust')).toBeVisible({timeout:15000});
  await expect(page.locator('#remote-fingerprint')).toHaveText(/^SHA256:[A-Za-z0-9+/]{43}$/);
  await expect(page.locator('#remote-password')).toHaveValue('');
  assert.equal(posts.length,1);assert.equal(posts[0].password,'fixture-password');
  await page.locator('#remote-trust').click();
  await expect(page.locator('#cloud-status')).toHaveText('可以使用',{timeout:15000});
  await expect(page.locator('#remote-host-trust')).toBeHidden();
  await expect(page.locator('#remote-config-status')).toContainText('连接已建立');
  assert.equal(posts[1].trust_fingerprint.length,50);
  assert(!fs.readFileSync(info.config_file,'utf8').includes('fixture-password'));
  console.log('PASS real form saves, confirms SSH fingerprint before login, then enables cloud processing');

  await page.evaluate(()=>{
   state.records.unshift({execution:'cloud',serverId:deployment.server_id,id:'a'.repeat(32),uploadId:'b'.repeat(32),fileName:'原服务器视频.mp4',ratio:[16,9],status:'succeeded',created:new Date().toISOString()});persist();renderHistory();
  });
  await page.locator('#remote-password').fill('wrong-password');await page.locator('#remote-save').click();
  await expect(page.locator('#remote-config-status')).toContainText('登录失败',{timeout:15000});
  await expect(page.locator('#remote-password')).toHaveValue('');
  assert(!fs.readFileSync(info.config_file,'utf8').includes('wrong-password'));
  console.log('PASS authentication error is readable and passwords stay out of saved settings');

  await page.locator('#remote-auth').selectOption('key');
  await expect(page.locator('#remote-password-row')).toBeHidden();await expect(page.locator('#remote-key-help')).toBeVisible();
  await page.locator('#remote-auth').selectOption('password');
  await page.locator('#remote-host').fill('127.0.0.2');await page.locator('#remote-password').fill('fixture-password');
  await page.locator('#remote-save').click();
  await expect(page.locator('#remote-config-status')).toContainText('暂时无法连接',{timeout:15000});
  await expect(page.locator('#cloud-status')).toHaveText('未连接');
  const settings=await (await page.request.get(info.base+'/api/v1/remote-config')).json();
  assert.equal(settings.config.host,'127.0.0.2');assert(!JSON.stringify(settings).includes('password":'));
  await page.reload();await page.locator('[data-view=settings]').click();
  await expect(page.locator('#remote-host')).toHaveValue('127.0.0.2');await expect(page.locator('#remote-password')).toHaveValue('');
  const storage=await context.storageState();assert(!JSON.stringify(storage).includes('fixture-password'));assert(!JSON.stringify(storage).includes('wrong-password'));
  await page.locator('[data-view=history]').click();await expect(page.locator('.history-card')).toHaveCount(1);
  await expect(page.locator('.history-card')).toBeDisabled();await expect(page.locator('.history-card')).toContainText('其他服务器');
  const requests=[];page.on('request',r=>requests.push(r.url()));
  await page.evaluate(()=>restore(state.records[0]));await expect(page.locator('#message-text')).toContainText('服务器配置已改变');
  assert(!requests.some(url=>url.includes('/tasks/')),'An old record must never query the new server');
  console.log('PASS offline configuration persists after reload; old remote records cannot reach a new server');

  await page.locator('[data-view=settings]').click();
  const before=posts.length;await page.locator('#remote-port').fill('0');await page.locator('#remote-save').click();
  assert.equal(posts.length,before,'Invalid browser fields must not submit');await page.locator('#remote-port').fill(String(info.ssh_port));
  fs.mkdirSync('runtime/remote-config',{recursive:true});
  for(const width of [1440,390]){
   await page.setViewportSize({width,height:1100});
   assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),`Settings fit ${width}px`);
   await page.screenshot({path:`runtime/remote-config/settings-${width}.png`,fullPage:true});
  }
  assert.deepEqual(errors,[]);console.log('PASS field validation, desktop/mobile layout and no browser errors');
  await context.close();
 }catch(error){console.error(stderr.slice(-4000));throw error;}
 finally{
  if(browser)await browser.close();server.stdin.end('\n');
  if(server.exitCode===null)await new Promise(resolve=>{const timer=setTimeout(()=>{server.kill();resolve();},7000);server.once('exit',()=>{clearTimeout(timer);resolve();});});
 }
})().catch(error=>{console.error(error);process.exitCode=1;});
