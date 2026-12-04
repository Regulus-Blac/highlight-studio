"""Rebuild report diagrams as editable SVG and 2x PNG. Requires Pillow."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import math,html
OUT=Path(__file__).resolve().parents[1]/'docs/report-diagrams'
OUT.mkdir(exist_ok=True)
FONT='C:/Windows/Fonts/msyh.ttc'
class Canvas:
 def __init__(self,name,title,h=760):
  self.name=name;self.h=h;self.im=Image.new('RGB',(3000,h*2),'white');self.d=ImageDraw.Draw(self.im);self.svg=[]
  # The report caption supplies the title; keep the drawing itself compact.
 def text(self,x,y,t,size=24):
  for i,s in enumerate(t.split('\n')):
   yy=y+i*(size+12);self.d.text((x*2,yy*2),s,font=ImageFont.truetype(FONT,size*2),fill='#252b33')
   self.svg.append(f'<text x="{x}" y="{yy+size}" font-size="{size}" fill="#252b33">{html.escape(s)}</text>')
 def box(self,x,y,w,h,t,ellipse=False):
  coords=(x*2,y*2,(x+w)*2,(y+h)*2)
  if ellipse:
   self.d.ellipse(coords,fill='#eef5fa',outline='#46677e',width=3);self.svg.append(f'<ellipse cx="{x+w/2}" cy="{y+h/2}" rx="{w/2}" ry="{h/2}" fill="#eef5fa" stroke="#46677e"/>')
  else:
   radius=14 if self.name in ('02-activity','09-state') else 0
   fill='#f1f5f8' if t else '#ffffff'
   self.d.rounded_rectangle(coords,radius=radius*2,fill=fill,outline='#566475',width=3)
   self.svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="{fill}" stroke="#566475" stroke-width="1.5"/>')
  lines=t.split('\n')
  for i,s in enumerate(lines):
   width=self.d.textlength(s,font=ImageFont.truetype(FONT,48))/2
   self.text(x+(w-width)/2,y+(h-len(lines)*36)/2+i*36,s)
 def line(self,pts,label='',arrow=True,dash=False):
  
  for (x1,y1),(x2,y2) in zip(pts,pts[1:]):
   length=math.hypot(x2-x1,y2-y1)
   if dash:
    for k in range(0,int(length),14):
     a=k/length;b=min(k+8,length)/length;self.d.line([(2*(x1+(x2-x1)*a),2*(y1+(y2-y1)*a)),(2*(x1+(x2-x1)*b),2*(y1+(y2-y1)*b))],fill='#46677e',width=3)
   else:self.d.line([(x1*2,y1*2),(x2*2,y2*2)],fill='#46677e',width=3)
  self.svg.append('<polyline points="'+' '.join(f'{x},{y}' for x,y in pts)+'" fill="none" stroke="#46677e" stroke-width="2"'+(' stroke-dasharray="8 5"' if dash else '')+'/>')
  if arrow:
   x,y=pts[-1];px,py=pts[-2];a=math.atan2(y-py,x-px);p=[(x-12*math.cos(a-.4),y-12*math.sin(a-.4)),(x,y),(x-12*math.cos(a+.4),y-12*math.sin(a+.4))];self.d.line([(x*2,y*2) for x,y in p],fill='#46677e',width=3);self.svg.append('<polyline points="'+' '.join(f'{x},{y}' for x,y in p)+'" fill="none" stroke="#46677e" stroke-width="2"/>')
  if label:self.text(pts[0][0]+12,pts[0][1]+12 if pts[0][0]==pts[1][0] else pts[0][1]-38,label,21)
 def save(self):
  # Crop the former banner margin, retaining enough breathing room for labels.
  top=95
  self.im.crop((0,top*2,3000,self.h*2)).save(OUT/(self.name+'.png'),dpi=(300,300))
  (OUT/(self.name+'.svg')).write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="1500" height="{self.h-top}" viewBox="0 {top} 1500 {self.h-top}" font-family="Microsoft YaHei, sans-serif">'+''.join(self.svg)+'</svg>',encoding='utf-8')
 def activation(self,x,y,h):
  self.d.rectangle(((x-7)*2,y*2,(x+7)*2,(y+h)*2),fill='white',outline='#566475',width=2)
  self.svg.append(f'<rect x="{x-7}" y="{y}" width="14" height="{h}" fill="white" stroke="#566475"/>')

def build():
 c=Canvas('01-progress','项目进度｜从模型方案到可演示产品',570)
 for i,(a,b) in enumerate([('10月23日','F1 归档\n产品仓库建立'),('11月5—6日','真实 GPU 验收\n双画幅与成片'),('11月26日','单段／拼接导出\n预览与媒体兼容'),('11月27日','本机优先启动\n远端离线可演示'),('12月3日','网页配置服务器\n认证与身份隔离')]):
  x=60+i*280;c.box(x,180,250,190,a+'\n'+b)
  if i<4:c.line([(x+250,275),(x+280,275)])
 c.text(60,440,'节点依据：仓库变更记录与既有验收记录；不表示连续投入工时。');c.save()
 c=Canvas('02-activity','UML 活动图｜分析、复核与导出',930)
 for y,t in [(130,'导入视频 · 选择目标画幅'),(250,'提交任务 · 轮询状态'),(390,'检查分析结果'),(530,'选择片段 · 调整边界'),(670,'生成导出快照 · 排队编码'),(810,'下载文件 · 保留任务记录')]:
  c.box(130,y,650,75,t)
  if y<810:c.line([(455,y+75),(455,{130:250,250:390,390:530,530:670,670:810}[y])])
 c.line([(780,287),(980,287)],'[失败]');c.box(980,250,450,100,'显示错误\n重新导入或新建重试')
 c.line([(780,427),(980,427)],'[空预测]');c.box(980,390,450,100,'仅导出空 JSONL\n不生成空 MP4')
 c.line([(780,567),(980,567)],'[全部取消勾选]');c.box(980,530,450,100,'禁用拼接导出\n重新选择片段')
 c.text(850,735,'单段导出：只提交该段\n拼接导出：提交已选片段\n两者均使用已应用的边界',23);c.save()
 c=Canvas('04-architecture','组件视图｜同源网页与两条处理路径',780)
 c.box(470,130,560,90,'浏览器工作台 · HTML / CSS / JS')
 c.box(470,300,560,110,'本机启动器 / 路由代理\n连接状态 · 配置保存 · 服务器身份隔离')
 c.line([(750,220),(750,300)],'HTTP / v1')
 c.box(60,510,610,150,'本机媒体模拟服务\nSQLite + 单 worker + FFmpeg\nmock=true · 固定规则生成测试片段')
 c.box(830,510,610,150,'远程真实服务\nSQLite + 单 worker + F1 + FFmpeg\nmock=false · GPU 选帧与构图')
 c.line([(540,410),(540,460),(360,460),(360,510)])
 c.line([(960,410),(960,460),(1120,460),(1120,510)])
 c.text(60,700,'本机 HTTP',23);c.text(850,700,'SSH 加密连接 → 远端回环 HTTP',23);c.save()
 c=Canvas('05-classes','UML 类图｜关键实现类及依赖',840)
 boxes=[(480,140,540,170,'TaskWorker\nstore / adapter / media\nstart() · run_once() · close()'),(50,490,410,220,'«protocol» ModelAdapter\npredict(request): dict\n返回 v1 预测对象'),(550,490,410,220,'TaskStore\nroot / database / uploads\nclaim() · finish()\nget_task()'),(1050,490,400,220,'MediaService\nstore\npreview() · create()\nrun_once()')]
 for x,y,w,h,t in boxes:
  c.box(x,y,w,h,'');head,*body=t.split('\n');c.text(x+16,y+10,head,23);c.line([(x,y+52),(x+w,y+52)],arrow=False);c.text(x+16,y+68,'\n'.join(body),23)
 c.line([(560,310),(560,375),(250,375),(250,490)],dash=True)
 c.line([(750,310),(750,490)],dash=True)
 c.line([(940,310),(940,375),(1250,375),(1250,490)],dash=True)
 c.line([(1250,710),(1250,760),(750,760),(750,710)],dash=True)
 c.text(60,790,'箭头表示使用依赖；协议定义与方法名对应当前代码，不表示数据库实体继承。',22);c.save()
 c=Canvas('06-crop','裁剪策略｜由源画幅和目标比例确定分支',660)
 c.box(60,240,340,100,'源视频 + 目标画幅')
 for y,t in [(130,'普通横／纵裁剪\nRetargetVid x + G1 y'),(310,'近等比例 16:9\nF1 二维头预测位置与尺度'),(490,'近等比例 9:16\n最大合法居中框')]:
  c.box(720,y,690,110,t);c.line([(400,290),(550,290),(550,y+55),(720,y+55)])
 c.save()
 c=Canvas('07-frames','帧与片段｜原片坐标保持不变',570)
 c.text(60,130,'模型选帧');c.text(60,290,'连续片段');c.text(60,440,'输出顺序')
 for i,t in enumerate(['10','11','12','30','31']):
  x=400+i*180;c.box(x,120,130,80,t);c.box(x,430,130,80,str(i));c.line([(x+65,200),(x+65,270)])
 c.box(390,270,510,80,'[10, 13) · 3 帧');c.box(930,270,330,80,'[30, 32) · 2 帧')
 for center,targets in [(645,[465,645,825]),(1095,[1005,1185])]:
  c.line([(center,350),(center,390)],arrow=False)
  c.line([(targets[0],390),(targets[-1],390)],arrow=False)
  for x in targets:c.line([(x,390),(x,430)])
 c.text(60,525,'半开区间：包含起点，不包含终点；拼接移除间隙，不改写原片帧号。',22);c.save()
 c=Canvas('08-sequence','UML 时序图｜异步预测、编辑与导出',1040)
 xs=[140,440,740,1040,1350]
 for x,t in zip(xs,['浏览器','HTTP API','任务存储','单 worker','模型／媒体']):
  c.box(x-100,120,200,70,t);c.line([(x,190),(x,950)],arrow=False,dash=True)
 for x,y,h in [(440,230,155),(740,300,30),(1040,440,225),(1350,510,85),(440,720,95),(1350,860,35),(440,930,30)]:c.activation(x,y,h)
 for y,a,b,t in [(240,0,1,'上传并提交分析'),(310,1,2,'保存排队任务'),(380,1,0,'返回任务编号'),(450,3,2,'领取待执行任务'),(520,3,4,'调用分析模型'),(590,4,3,'返回结果或错误'),(660,3,2,'保存最终状态'),(730,0,1,'查询结果与预览'),(800,0,1,'提交编辑后导出'),(870,3,4,'按方案生成视频'),(940,0,1,'查询并下载成片')]:
  c.line([(xs[a],y),(xs[b],y)],arrow=True,dash=y in (380,590));c.text(min(xs[a],xs[b])+10,y-32,t,23)
 c.text(60,995,'轮询可重复；分析与导出分别记录状态；失败返回错误，不生成伪成功结果。',22);c.save()
 c=Canvas('09-state','UML 状态图｜预测任务生命周期',690)
 for x,y,t in [(80,240,'queued\n等待执行'),(590,240,'running\n正在预测'),(1110,140,'succeeded\n结果已保存'),(1110,440,'failed\n错误已保存'),(80,440,'cancelled\n用户取消')]:c.box(x,y,310,110,t)
 c.line([(390,295),(590,295)],'worker 领取')
 c.line([(900,270),(1000,270),(1000,195),(1110,195)])
 c.line([(900,320),(1000,320),(1000,495),(1110,495)])
 c.line([(235,350),(235,440)],'用户取消')
 c.text(1080,105,'预测成功',22);c.text(1020,570,'异常／超时／重启恢复',22)
 c.text(60,610,'仅 queued 可取消；重启遗留 running 记为 failed；重试创建新任务，不回写旧终态。',22);c.save()
 c=Canvas('10-deployment','UML 部署图｜单操作者的受控演示环境',760)
 c.box(50,140,650,510,'');c.text(80,165,'«device» 操作者电脑')
 c.box(100,240,550,110,'«artifact» 浏览器前端\nlocalStorage：记录与已应用编辑')
 c.box(100,450,550,150,'«executionEnvironment» Python 启动器\n回环网页 · 本机模拟 · SSH 连接\n普通配置落盘；密码仅进程内存')
 c.line([(375,350),(375,450)],'HTTP')
 c.box(870,140,580,510,'');c.text(900,165,'«device» Linux GPU 主机')
 c.box(920,240,480,130,'«executionEnvironment» 产品后端\n任务队列 · SQLite · 文件目录')
 c.box(920,470,480,130,'«executionEnvironment» 推理环境\n固定 F1 资产 · CUDA · FFmpeg')
 c.line([(1160,370),(1160,470)],'子进程调用')
 c.line([(650,525),(780,525),(780,305),(920,305)])
 c.text(715,200,'SSH',23);c.text(60,700,'远端 HTTP 仅回环监听；模型和素材留在对应服务目录，不提供匿名公网入口。',23);c.save()

if __name__=='__main__':build()
