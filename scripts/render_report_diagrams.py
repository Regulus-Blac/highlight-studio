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
 def box(self,x,y,w,h,t,ellipse=False,fill=None):
  coords=(x*2,y*2,(x+w)*2,(y+h)*2)
  if ellipse:
   self.d.ellipse(coords,fill='#c9e4fa',outline='#6ea5cd',width=2);self.svg.append(f'<ellipse cx="{x+w/2}" cy="{y+h/2}" rx="{w/2}" ry="{h/2}" fill="#c9e4fa" stroke="#6ea5cd"/>')
  else:
   radius=14 if self.name in ('02-activity','09-state') else 0
   fill=fill or ('#fffbb0' if self.name=='08-sequence' else '#ffffff')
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
 def diamond(self,x,y,w,h,t):
  pts=[(x+w/2,y),(x+w,y+h/2),(x+w/2,y+h),(x,y+h/2)]
  self.d.polygon([(a*2,b*2) for a,b in pts],fill='#fff3c4',outline='#8d8264',width=2)
  self.svg.append('<polygon points="'+' '.join(f'{a},{b}' for a,b in pts)+'" fill="#fff3c4" stroke="#8d8264"/>')
  for i,s in enumerate(t.split('\n')):
   width=self.d.textlength(s,font=ImageFont.truetype(FONT,48))/2
   self.text(x+(w-width)/2,y+h/2-18+i*36,s)


def build():
 from report_reference_layouts import build as render
 render(Canvas)

if __name__=='__main__':build()
