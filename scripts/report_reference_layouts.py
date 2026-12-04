"""Reference-inspired report layouts; domain content belongs to Highlight Studio."""
def build(C):
 c=C('01-progress','',650)
 c.mapnode(70,300,300,100,'产品开发\n关键节点')
 entries=[(125,'10月23日','模型归档与建立仓库'),(225,'11月5—6日','真实分析与双画幅验收'),(325,'11月26日','单段与拼接视频导出'),(425,'11月27日','本机优先、离线可演示'),(525,'12月3日','网页配置服务器连接')]
 for y,date,t in entries:
  c.curve(370,350,600,y+30);c.mapnode(600,y,240,60,date,1)
  c.curve(840,y+30,970,y+30);c.mapnode(970,y,460,60,t,2,dot='#20a7d5')
 c.save()

 c=C('02-activity','',1100)
 c.box(550,115,330,65,'导入视频、选择画幅')
 c.box(550,240,330,65,'提交分析任务')
 c.diamond(595,365,240,110,'分析结果')
 c.box(160,395,250,70,'提示失败原因')
 c.box(1070,395,270,70,'导出空 JSONL')
 c.box(550,555,330,75,'检查并调整高光片段')
 c.diamond(595,710,240,110,'导出方式')
 c.box(220,865,360,75,'单段：只提交指定片段')
 c.box(900,865,360,75,'拼接：提交勾选片段')
 c.box(550,995,330,65,'生成并下载成片')
 for a,b in [(180,240),(305,365),(475,555),(630,710)]:c.line([(715,a),(715,b)])
 c.line([(595,420),(410,420)]);c.text(465,380,'失败',24)
 c.line([(835,420),(1070,420)]);c.text(890,380,'无高光',24)
 c.line([(595,765),(400,765),(400,865)]);c.text(455,725,'单段',24)
 c.line([(835,765),(1080,765),(1080,865)]);c.text(900,725,'拼接',24)
 c.line([(400,940),(400,1027),(550,1027)]);c.line([(1080,940),(1080,1027),(880,1027)])
 c.save()

 c=C('04-architecture','',800)
 c.mapnode(60,365,320,125,'Highlight Studio\n高光剪辑工作台')
 branches=[(165,'浏览器前端',['素材导入与画面预览','片段选择与时间调整','成片下载与任务记录'],'#19a9d2'),(405,'本机启动服务',['网页服务与路由代理','离线媒体模拟处理','服务器连接与配置'],'#efa914'),(645,'远程分析服务',['GPU 模型选段与构图','任务持久化与状态查询','FFmpeg 视频处理'],'#59ba65')]
 for y,title,leaves,color in branches:
  c.curve(380,427,565,y+32)
  c.mapnode(565,y,260,65,title,1,dot='#f46d62')
  for k,t in enumerate(leaves):
   yy=y-60+k*75;c.curve(825,y+32,980,yy+25);c.mapnode(980,yy,460,50,t,2,dot=color)
 c.save()

 c=C('05-classes','',780)
 def cls(x,y,w,name,attrs,methods):
  c.box(x,y,w,220,'');c.text(x+18,y+14,name,27)
  c.line([(x,y+58),(x+w,y+58)],arrow=False)
  c.text(x+18,y+72,attrs,23);c.line([(x,y+115),(x+w,y+115)],arrow=False)
  c.text(x+18,y+130,methods,23)
 cls(540,120,420,'TaskWorker','store / adapter / media','start() / run_once()\nclose()')
 cls(70,490,400,'ModelAdapter «protocol»','—','predict(request)')
 cls(550,490,400,'TaskStore','root / database / uploads','claim() / finish()\nget_task()')
 cls(1030,490,400,'MediaService','store','preview() / create()\nrun_once()')
 for sx,tx in [(600,270),(750,750),(900,1230)]:c.line([(sx,340),(sx,405),(tx,405),(tx,490)],dash=True)
 c.line([(1030,650),(950,650)],dash=True);c.save()

 c=C('06-crop','',780)
 c.box(560,115,380,70,'源视频尺寸、目标宽高比')
 c.diamond(580,270,340,150,'画幅关系')
 c.line([(750,185),(750,270)])
 for x,t in [(70,'普通横／纵裁剪'),(560,'近等比例 16:9'),(1050,'近等比例 9:16')]:
  c.box(x,540,380,105,t,ellipse=True)
 c.line([(580,345),(260,345),(260,540)])
 c.line([(750,420),(750,540)])
 c.line([(920,345),(1240,345),(1240,540)])
 c.text(90,680,'RetargetVid x + G1 y',25)
 c.text(565,680,'F1 预测二维位置与尺度',25)
 c.text(1090,680,'最大合法居中框',25);c.save()

 c=C('07-frames','',650)
 c.text(50,150,'原片帧号',27);c.text(50,330,'连续片段',27);c.text(50,510,'成片帧号',27)
 for i,t in enumerate(['10','11','12','30','31']):
  x=350+i*210;c.box(x,130,145,85,t,fill='#ffffff');c.box(x,490,145,85,str(i),fill='#ffffff');c.line([(x+72,215),(x+72,310)])
 c.box(330,310,605,90,'[10, 13) ：保留 3 帧');c.box(960,310,395,90,'[30, 32) ：保留 2 帧')
 for center,targets in [(632,[422,632,842]),(1157,[1052,1262])]:
  c.line([(center,400),(center,450)],arrow=False);c.line([(targets[0],450),(targets[-1],450)],arrow=False)
  for x in targets:c.line([(x,450),(x,490)])
 c.text(350,605,'原片位置仍为 10、11、12、30、31；成片按顺序连续播放。',24);c.save()

 c=C('08-sequence','',1240)
 xs=[150,450,750,1050,1350]
 for x,t in zip(xs,['浏览器','HTTP API','任务存储','任务执行器','模型 / 媒体']):
  c.box(x-115,120,230,75,t,fill='#fffba6');c.line([(x,195),(x,1170)],arrow=False,dash=True)
 for x,y,h in [(150,235,900),(450,235,200),(750,310,65),(1050,465,290),(1350,540,100),(450,810,325),(1350,970,75)]:c.activation(x,y,h)
 for y,a,b,t,ret in [(250,0,1,'上传并创建任务',False),(325,1,2,'保存排队任务',False),(420,1,0,'返回任务编号',True),(480,3,2,'领取任务',False),(555,3,4,'执行模型分析',False),(630,4,3,'预测结果 / 错误',True),(735,3,2,'保存任务结果',False),(825,0,1,'查询分析结果',False),(900,1,0,'返回高光与裁剪框',True),(975,0,1,'提交调整后导出',False),(1030,3,4,'生成成片',False),(1120,1,0,'查询完成后下载',True)]:
  c.line([(xs[a]+(7 if b>a else -7),y),(xs[b],y)],dash=ret);c.text(min(xs[a],xs[b])+18,y-35,t,24)
 c.save()

 c=C('09-state','',730)
 for x,y,t in [(80,300,'queued\n等待执行'),(610,300,'running\n正在分析'),(1140,140,'succeeded\n完成'),(1140,510,'failed\n失败'),(80,510,'cancelled\n已取消')]:c.box(x,y,280,105,t,ellipse=False,fill='#ffffff')
 c.line([(360,350),(610,350)],'领取任务')
 c.line([(890,330),(1000,330),(1000,192),(1140,192)],'成功')
 c.line([(890,380),(1000,380),(1000,562),(1140,562)])
 c.text(1010,440,'异常 / 超时',24);c.line([(220,405),(220,510)],'取消')
 c.text(80,665,'只有排队任务可取消；服务重启后，未完成的运行任务记为失败。',25);c.save()

 c=C('10-deployment','',830)
 c.box(60,140,610,585,'');c.box(850,140,590,585,'')
 c.text(90,165,'«device» 操作者电脑',27);c.text(880,165,'«device» GPU 主机',27)
 c.box(130,250,470,95,'浏览器\n网页交互、素材预览',fill='#ffffff')
 c.box(130,490,470,135,'Python 启动器\n本机模拟、路由代理\n服务器连接配置',fill='#ffffff')
 c.box(910,250,470,95,'产品后端\n任务队列、媒体处理',fill='#ffffff')
 c.box(910,490,470,135,'推理环境\n固定 F1 模型资产\nCUDA、FFmpeg',fill='#ffffff')
 c.line([(365,345),(365,490)],'HTTP')
 c.line([(1145,345),(1145,490)],'子进程调用')
 c.line([(600,555),(760,555),(760,297),(910,297)])
 c.text(700,370,'SSH',24);c.text(100,765,'本机与远端分别保存素材和任务；远端服务使用回环地址。',25);c.save()
