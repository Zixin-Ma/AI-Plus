import {DATA} from '../技术路线实证/evidence.mjs';
import {SCORE,CUES} from './score.mjs';
export const FPS=60;
export const STARTS=SCORE.map(s=>s.start);
export const DURATION=SCORE.at(-1).start+SCORE.at(-1).frames;
const W=1920,H=1080, ink='#EEF7F3', soft='#ACC1C7', faint='#75969C', line='#30505A', cyan='#7EE8D3', amber='#FFBE7A', deep='#0A1924', font='Noto Sans CJK SC, Noto Sans CJK JP, sans-serif', mono='DejaVu Sans, Noto Sans CJK SC, sans-serif';
const fl=x=>Number(x.toFixed(2)),limit=x=>Math.max(0,Math.min(1,x));
function ease(t,on,d=.5){const q=limit((t-on)/d);return q*q*(3-2*q)}
function txt(x,y,v,size=34,color=ink,weight=550,anc='start',fam=font){return '<text x="'+fl(x)+'" y="'+fl(y)+'" fill="'+color+'" font-family="'+fam+'" font-size="'+size+'" font-weight="'+weight+'" text-anchor="'+anc+'">'+String(v).replaceAll('&','&amp;').replaceAll('<','&lt;')+'</text>'}
const number=(x,y,v,s,c=ink,w=650,a='start')=>txt(x,y,v,s,c,w,a,mono);
function box(x,y,w,h,f='none',r=0,c='',sw=1){return '<rect x="'+fl(x)+'" y="'+fl(y)+'" width="'+fl(Math.max(0,w))+'" height="'+fl(Math.max(0,h))+'" rx="'+r+'" fill="'+f+'"'+(c?' stroke="'+c+'" stroke-width="'+sw+'"':'')+'/>'}
function path(d,col,sw=3,fill='none',dash=''){return '<path d="'+d+'" fill="'+fill+'" stroke="'+col+'" stroke-width="'+sw+'" stroke-linecap="round" stroke-linejoin="round"'+(dash?' stroke-dasharray="'+dash+'"':'')+'/>'}
const L=(x,y,u,v,c=line,w=2,d='')=>path('M'+fl(x)+' '+fl(y)+'L'+fl(u)+' '+fl(v),c,w,'none',d);
function dot(x,y,r,c,stroke='',w=2){return '<circle cx="'+fl(x)+'" cy="'+fl(y)+'" r="'+fl(r)+'" fill="'+c+'"'+(stroke?' stroke="'+stroke+'" stroke-width="'+w+'"':'')+'/>'}
function group(s,o=1,dx=0,dy=0){return o<=0?'':'<g opacity="'+fl(o)+'" transform="translate('+fl(dx)+' '+fl(dy)+')">'+s+'</g>'}
const enter=(s,t,on,d=.43)=>{const p=ease(t,on-.07,d);return group(s,p,0,10*(1-p))};
const show=(s,t,on,d=.35)=>group(s,ease(t,on-.06,d));
function linePoints(points,c,w=4){return path(points.map(([x,y],i)=>(i?'L':'M')+fl(x)+' '+fl(y)).join(' '),c,w)}
function lightLine(points,c=cyan,w=3){return group(linePoints(points,c,w+12),.055)+group(linePoints(points,c,w+5),.18)+linePoints(points,c,w)}
function signal(x,y,col=cyan,r=7){return dot(x,y,r+13,'none',col,1)+group(dot(x,y,r+6,col),.16)+dot(x,y,r,col)}
function clip(s,id,x,y,w,h){if(w<=0||h<=0)return '';return '<defs><clipPath id="'+id+'">'+box(x,y,w,h,'white')+'</clipPath></defs><g clip-path="url(#'+id+')">'+s+'</g>'}
const chip=(x,y,w,s,bg,fg)=>box(x,y,w,48,bg,8)+txt(x+w/2,y+33,s,25,fg,650,'middle');
function arrow(x,y,u,c=cyan){return L(x,y,u,y,c,3)+path('M'+(u-12)+' '+(y-7)+'l12 7 -12 7',c,3)}
function grid(x,y,w,h,n,m){let a='';for(let j=0;j<=n;j++)a+=L(x+j*w/n,y,x+j*w/n,y+h,'#27434C',1);for(let j=0;j<=m;j++)a+=L(x,y+j*h/m,x+w,y+j*h/m,'#27434C',1);return a;}
function gradients(){return '<defs><linearGradient id="bg" x2="1" y2=".8"><stop stop-color="#091722"/><stop offset=".56" stop-color="#112B37"/><stop offset="1" stop-color="#081A24"/></linearGradient><linearGradient id="wash" x2="1" y2="0"><stop stop-color="#07151E" stop-opacity=".97"/><stop offset=".31" stop-color="#07151E" stop-opacity=".88"/><stop offset=".61" stop-color="#07151E" stop-opacity=".08"/><stop offset="1" stop-color="#07151E" stop-opacity=".02"/></linearGradient><linearGradient id="teal" x2="1" y2="0"><stop stop-color="#348C89"/><stop offset="1" stop-color="#8AF1D7"/></linearGradient></defs>';}
const light='#F5F4EC', white='#FFFDF6', pen='#152F3C', sub='#47606B', rule='#CBD5CF', blue='#126B78', rust='#A74728', sea='#DDEBE5';
const labels=['整体路线','诊断与规划','气体识别','轴承寿命','发动机寿命','发布准入','组件消融','系统验证'];
const sources=['系统架构 · 项目报告第 4–5 节','policy.diagnose / read_plan  ·  continue_mlp','prototype.combine_gas_views  ·  11 条配对开发流，各 10 轮','bearing._lifetime_curve  ·  FEMTO 六台整机留一','engine._training_residual / _calibrate_ordinal','contest_submission.eligible  ·  final_request / read_final','发动机公开增长池回放  ·  固定顺序 3、5、8，各 10 轮','项目报告表 11  ·  企业赛同阶段平台试运行'];
const isDark=i=>[0,2,4,5,7].includes(i);
const lightMode={ink:pen,sub,accent:blue,warn:rust,line:rule,panel:white,back:light};const darkMode={ink,sub:soft,accent:cyan,warn:amber,line,panel:'#112C38',back:'url(#bg)'};
function capAt(s,t,on,d=.48){return group(s,ease(t,on-.09,d));}
function traced(points,col,t,on,len,id){
 const x=Math.min(...points.map(p=>p[0]))-6,w=Math.max(...points.map(p=>p[0]))-x+8;
 return clip(lightLine(points,col,3),id,x,250,w*ease(t,on-.05,len),570);
}
function tickbar(x,y,w,value,max,col,t,on){return box(x,y,w*value/max*ease(t,on-.10,.75),16,col,4)}
function brand(i,m){
 let s='';
 s+=box(83,48,8,23,m.accent,2)+box(96,39,8,32,m.accent,2)+box(109,53,8,18,m.accent,2)+txt(133,69,'智续引擎',32,m.ink,720)+L(296,39,296,72,m.line,2)+txt(322,66,'工业模型自主续训',26,m.sub,550);
 s+=txt(1827,65,'北京交通大学  /  别让模型飘了',25,m.sub,550,'end')+L(87,101,1830,101,m.line,2);
 s+=txt(89,168,labels[i],28,m.accent,720)+txt(86,250,SCORE[i].title,57,m.ink,740);
 return s;
}
function footer(i,m){const x=88,y=866,w=40,g=9;
 let s=L(88,837,1830,837,m.line,2)+txt(88,899,sources[i],24,m.sub,500);
 for(let j=0;j<8;j++)s+=box(1448+j*(w+g),y,w,7,j<=i?m.accent:m.line,3);
 return s;
}
function subtitles(f){let t=f*1000/FPS;let c=CUES.find((v,j)=>v.startMs<=t&&t<(CUES[j+1]&&CUES[j+1].startMs-v.endMs<140?CUES[j+1].startMs:v.endMs));return box(0,944,W,136,'#071722')+L(87,945,1830,945,'#36515A',1)+(c?txt(960,1028,c.text,45,ink,550,'middle'):'')+box(0,1076,W,4,'#29474C')+box(0,1076,W*f/(DURATION-1),4,'url(#teal)');}
const format=(n,d=2)=>n.toFixed(d).replace('-','−');
const signed=(n,d=3)=>(n>0?'+':'')+format(n,d);
const section=(x,y,v,dark=false)=>txt(x,y,v,31,dark?ink:pen,670);
function activityMark(kind,cx,cy,t){
 const col=kind===1?amber:cyan;
 let s=dot(cx,cy,62,'#0E2D39','#34606A',1.5)+dot(cx,cy,48,'none','#31525F',1);
 if(kind===0){
  for(let k=0;k<3;k++){
   const pts=Array.from({length:49},(_,j)=>{let u=j/48;return[cx-45+90*u,cy+18-17*k-7*Math.sin(u*Math.PI*4+.60*t+k)-4*Math.sin(11*u+k)];});
   s+=group(linePoints(pts,k===1?col:'#7EADB7',k===1?3:2),k===1?1:.8);
  }
 }else if(kind===1){
  s+=dot(cx,cy,34,'none',col,3)+dot(cx,cy,15,'none',col,3);
  for(let k=0;k<8;k++){const a=k*Math.PI/4+.14*t;s+=dot(cx+25*Math.cos(a),cy+25*Math.sin(a),5.2,col);}
 }else{
  for(let k=0;k<13;k++){const a=k*Math.PI*2/13+.09*t;const pts=[[cx+13*Math.cos(a),cy+13*Math.sin(a)],[cx+31*Math.cos(a+.22),cy+31*Math.sin(a+.22)],[cx+44*Math.cos(a+.27),cy+44*Math.sin(a+.27)]];s+=linePoints(pts,k%3===0?'#88E7D8':'#659BA8',3);}
  s+=dot(cx,cy,10,'#367A80',cyan,2);
 }
 return s;
}
function opening(t,b){
 let s='';
 for(let j=0;j<7;j++)s+=group(path('M '+(1040+j*48)+' 60 C '+(1110+j*45)+' 185 '+(1370+j*59)+' 120 1940 '+(205+j*19),'#335766',1),.48);
 s+=box(86,46,7,24,cyan,2)+box(99,38,7,32,cyan,2)+box(112,49,7,21,cyan,2)+txt(138,69,'北京交通大学',30,ink,650)+txt(1828,68,'别让模型飘了',27,soft,550,'end')+L(87,103,1830,103,line,2);
 s+=txt(81,250,'智续引擎',108,ink,750)+txt(632,235,'工业模型自主续训与安全发布',50,cyan,630);
 const tasks=[['气体识别','阵列响应','六类气体判别',b.gas],['轴承寿命','双轴振动','剩余寿命（分钟）',b.life],['发动机寿命','传感器与工况','剩余寿命（循环）',b.life+.15]];
 tasks.forEach(([name,input,out,on],j)=>{
  const x=88+j*592;
  s+=box(x,327,555,212,'#102C38',19,'#375864',1.6)+activityMark(j,x+91,431,t);
  s+=txt(x+176,397,name,39,ink,680)+txt(x+178,454,input,26,soft,500)+enter(txt(x+177,501,'→  '+out,28,cyan,630),t,on);
 });
 const loc=[145,566,995,1431],stages=['诊断漂移','规划动作','小模型续训','公开复测与发布'],on=[b.diag,b.plan,b.plan+.4,b.test];
 s+=enter(txt(91,648,'每轮更新流程',28,soft,620),t,b.data);
 stages.forEach((v,j)=>{
  const x=loc[j];s+=dot(x,738,13,'#15313E','#466875',2);
  if(j<3){const xa=x+233,xb=loc[j+1]-40,progress=ease(t,on[j+1]-.23,.7);s+=arrow(xa,738,xb,'#42616A');s+=L(xa,738,xa+(xb-xa)*progress,738,cyan,3);if(progress>0&&progress<1)s+=signal(xa+(xb-xa)*progress,738,cyan,4);}
  s+=txt(x+28,750,v,33,soft,550)+capAt(dot(x,738,8,cyan)+txt(x+28,750,v,33,ink,690),t,on[j]);
 });
 s+=enter(path('M1580 773v43H148v-41','#386D73',2,'none','6 8')+txt(880,862,'采用的检查点与裁决记录进入下一轮',26,soft,550,'middle'),t,b.ship);
 const roles=enter(txt(105,914,'通义千问',25,cyan,680)+txt(248,914,'选择训练和发布动作',25,soft),t,b.controller)
  +enter(txt(996,914,'工业小模型',25,cyan,680)+txt(1160,914,'负责逐条预测',25,soft),t,b.worker);
 return s+roles;
}
function planning(t,b){
 let s=section(92,334,'诊断摘要')+section(718,334,'千问选择训练方案')+section(1342,334,'生成候选模型');
 [92,718,1342].forEach((x,i)=>{s+=L(x,362,x+(i===2?475:506),362,rule,2);});
 s+=enter(txt(95,427,'特征均值差 / 训练标准差',33,pen,650)+txt(96,476,'保留绝对偏移最大的两个特征',27,sub),t,b.scale);
 s+=enter(txt(95,566,'分组定位误差',32,blue,660)+txt(95,614,'气体类别 · 振幅组 · 运行工况',27,sub),t,b.group);
 s+=enter(txt(96,710,'静态参照',27,sub,650)+txt(263,710,'衡量长期收益',29,pen,620),t,b.stat)+enter(txt(96,766,'当前模型',27,sub,650)+txt(263,766,'衡量本轮更新',29,pen,620),t,b.parent);
 [['continue','沿用修正层',b.carry],['refit','重拟合修正层',b.refit],['adam','仅更新骨干',b.adam]].forEach(([k,v,on],j)=>{const y=432+83*j;s+=L(721,y+24,1218,y+24,rule,1);s+=enter(number(723,y,k,31,blue,660)+txt(939,y,v,33,pen,600),t,on);});
 s+=enter(txt(722,745,'学习率',27,sub,600)+chip(832,709,158,'半档',sea,blue),t,b.half)+enter(chip(1012,709,158,'全档',sea,blue),t,b.full);
 const cx=1580,cy=456;
 function plate(y,w,h,fill,c){let a=w/2,z=h/2;return path('M'+(cx-a)+' '+y+'l'+a+' '+(-z)+' '+a+' '+z+' '+(-a)+' '+z+' z',c,2,fill);}
 s+=plate(cy+43,216,49,'#DDEAE6','#73A3A0')+plate(cy+23,216,49,'#E5EFEB','#73A3A0')+plate(cy+3,216,49,'#EFF6EE','#73A3A0');
 s+=enter(txt(cx,578,'当前检查点',34,pen,650,'middle')+txt(cx,629,'恢复骨干权重与优化器状态',26,sub,550,'middle'),t,b.checkpoint);
 s+=enter(box(1351,692,452,82,sea,13)+txt(1384,747,'内部选型',30,blue,680),t,b.select);
 s+=enter(arrow(1518,733,1558,blue)+txt(1583,747,'单个候选',30,blue,680),t,b.one,.23);
 [0,1].forEach(j=>{const lo=j?1230:602,hi=j?1321:686,a=j?b.checkpoint:b.plan;const z=ease(t,a-.18,.8);s+=arrow(lo,510,hi,'#91A9A6')+L(lo,510,lo+(hi-lo)*z,510,blue,2.5);if(z>0&&z<1)s+=signal(lo+(hi-lo)*z,510,blue,4);});
 return s;
}
function gas(t,b){
 let s=section(92,337,'同一次 128 维阵列观测',true)+L(949,308,949,792,line,2);
 s+=enter(chip(93,376,300,'动力学曲线证据 K','#183F46',cyan),t,b.k)+enter(chip(413,376,313,'原始子空间证据 R','#243E4D','#BBD2DD'),t,b.r);
 s+=enter(txt(95,478,'沿六个类别去均值，再计算余弦一致性 c',27,soft,550),t,b.center);
 const xx=v=>133+(v+1)*301, yy=v=>699-(v-.7)*425;
 const angle=ease(t,b.clash-.16,1.1)*Math.PI*2/3;const c=Math.cos(angle),alpha=.7+.3*Math.max(c,0);
 s+=L(xx(-1),yy(.7),xx(1.13),yy(.7),faint,2)+L(xx(-1),yy(.7)+2,xx(-1),yy(1)-13,faint,2);
 for(const v of [-1,0,1])s+=L(xx(v),yy(.7),xx(v),yy(.7)+7,faint,2)+number(xx(v),yy(.7)+36,v,23,soft,550,'middle');
 for(const v of [.7,1])s+=number(xx(-1)-12,yy(v)+5,v.toFixed(2),21,soft,550,'end');
 s+=txt(790,737,'c',23,soft)+txt(93,534,'动力学权重',25,soft);
 const pts=[[xx(-1),yy(.7)],[xx(0),yy(.7)],[xx(1),yy(1)]];
 s+=traced(pts,cyan,t,b.dir,.85,'gasResponse')+show(signal(xx(c),yy(alpha),cyan,6),t,b.agree)+enter(txt(96,792,'权重 = 0.70 + 0.30 × max(0, c)',30,ink,630),t,b.dir);
 const benchBlend=ease(t,b.streams-.15,.55); const leftGraphic=s; s='';
 const gx=1075,gw=686,gy=697,gh=242,min=-10,max=40;
 const Y=v=>gy-(v-min)*gh/(max-min);
 for(const v of [-10,0,10,20,30,40])s+=L(gx,Y(v),gx+gw,Y(v),v===0?faint:line,v===0?2:1)+number(gx-13,Y(v)+7,v,20,soft,500,'end');
 s+=txt(1008,413,'收益（%）',24,soft)+dot(1310,399,6,'#102C37','#B9CBD6',2)+txt(1325,407,'对照模型',24,soft)+dot(1508,399,6,cyan)+txt(1523,407,'我们的模型',24,cyan);
 DATA.gas.forEach((d,i)=>{const x=gx+(i+.5)*gw/11;const u=ease(t,b.streams+i*.026,.75);
 s+=number(x,734,i,20,soft,500,'middle');
 s+=capAt(L(x-4,Y(d[0]),x+4,Y(d[0]+(d[1]-d[0])*u),'#587D86',3)+dot(x-4,Y(d[0]),6,'#102C37','#B9CBD6',2)+dot(x+4,Y(d[0]+(d[1]-d[0])*u),6,cyan),t,b.streams+i*.026);
 });
 s+=txt(1771,762,'开发顺序',21,soft,500,'end');
 const meanRow=txt(1008,804,'11 流均值',26,soft)+number(1181,806,format(DATA.gasMeans[0])+'%',37,ink,650)+arrow(1346,793,1414,soft)
  +number(1445,806,format(DATA.gasMeans[1])+'%',37,cyan,700);
 s+=enter(meanRow,t,b.compareMeans);
 s+=L(1181,816,1181+134*ease(t,b.first-.11,.28),816,soft,3)+L(1445,816,1445+152*ease(t,b.second-.11,.28),816,cyan,3);
 const measured=section(1007,337,'换样本回放的最低阶段收益',true)+s;const cx=1390,cy=594,r=151;
 let compass=section(1007,337,'两路证据的方向与一致性',true)+txt(1010,410,'中心化证据张成的平面  /  角度示意',25,soft);
 for(const v of [.36,.70,1])compass+=dot(cx,cy,r*v,'none','#365861',1);
 for(let j=0;j<12;j++){const q=j*Math.PI/6;compass+=L(cx+Math.cos(q)*r*.87,cy-Math.sin(q)*r*.87,cx+Math.cos(q)*r,cy-Math.sin(q)*r,'#50757C',1);}
 const px=cx+r*Math.cos(angle),py=cy-r*Math.sin(angle);
 compass+=show(lightLine([[cx,cy],[cx+r,cy]],'#A7BCCC',3)+txt(cx+r+17,cy+10,'R',32,ink,670),t,b.r);
 compass+=show(lightLine([[cx,cy],[px,py]],cyan,4)+signal(px,py,cyan,6)+txt(px+9,py-19,'K',32,cyan,670),t,b.k);
 if(angle>.12)compass+=show(path('M'+(cx+58)+' '+cy+'A58 58 0 0 0 '+fl(cx+58*Math.cos(angle))+' '+fl(cy-58*Math.sin(angle)),amber,3),t,b.clash);
 compass+=enter(txt(1011,792,'权重',28,soft)+number(1110,798,(.70+.30*Math.max(0,Math.cos(angle))).toFixed(2),51,cyan,700)+txt(1416,790,'c = cos θ',32,ink,600),t,b.dir);
 return leftGraphic+group(compass,1-ease(benchBlend,0,.5))+group(measured,ease(benchBlend,.5,.5));
}
function bearing(t,b){
 let s=section(90,338,'启用成熟寿命校正的两条路径')+L(932,308,932,794,rule,2);
 s+=txt(93,396,'近末端：寿命标签 ≤ 本轮寿命第 90 百分位的 2%',25,sub);
 s+=enter(box(92,433,782,69,sea,12)+txt(117,478,'常规',29,blue,700)+txt(283,478,'近末端占比 ≥ 5%',36,pen,680),t,b.five);
 s+=enter(txt(104,554,'或',30,sub,650)+L(156,543,874,543,rule,1),t,b.sparse);
 s+=enter(txt(115,624,'近末端至少 12 条，且占比 ≥ 2.5%',34,pen,650),t,b.twelve);
 s+=enter(txt(115,690,'且零寿命记录 ≥ 3 种不同频带指纹',34,blue,680),t,b.uniq);
 s+=enter(txt(115,766,'每轴取 0–2 与 6–12 kHz 能量，双轴合为四维。',25,sub),t,b.uniq);
 const basis=s; s='';
 s+=txt(987,391,'RMSE 差值（模型 − 对照，分钟）',25,sub);
 const x0=1582,k=22.6;const rows=DATA.bearing;
 s+=L(x0,417,x0,686,sub,2,'5 6');
 rows.forEach((r,j)=>{const y=437+44*j,d=r.after-r.before,p=ease(t,b.six+j*.065,.64),v=d*k*p,col=d<0?blue:rust;
 s+=txt(992,y+9,r.label,24,sub,600)+L(x0,y,x0+v,y,col,5)+capAt(dot(x0+v,y,6,col)+number(1828,y+7,signed(d,2),24,col,650,'end'),t,b.six+j*.065);
 });for(const n of [-15,-10,-5,0,5])s+=number(x0+n*k,707,n,21,sub,550,'middle');
 s+=enter(txt(987,771,'整机宏均',27,sub)+number(1141,776,'92.66',42,pen,650)+arrow(1297,760,1373,blue)+number(1404,776,'87.73',42,blue,680)+txt(1574,772,'分钟',26,sub),t,b.mean);
 s+=L(1141,786,1141+125*ease(t,b.before-.10,.30),786,sub,3)+L(1404,786,1404+125*ease(t,b.after-.10,.30),786,blue,3);
 s+=enter(txt(988,815,'配对 95% 区间 [−10.21, +0.23] 分钟',22,sub),t,b.after);
 const paired=section(988,338,'六台设备逐台留出')+s,mix=ease(t,b.six-.15,.56);
 let cover=section(988,338,'稀疏采样下的末端覆盖率')+txt(988,410,'每折训练集的近末端占比（%）',26,sub);
 const gx=1089,gw=608,gy=717;
 [0,2.5,5].forEach(v=>{const y=gy-v*46;cover+=L(gx,y,gx+gw,y,v===5?rust:rule,v===5?2:1,v===5?'6 8':'')+number(gx-16,y+8,v,23,sub,550,'end');});
 cover+=txt(gx+gw+9,gy-5*46+6,'5%',23,rust,650);
 DATA.bearing.forEach((g,i)=>{const h=g.cover*100*46*ease(t,b.five+i*.05,.7),x=gx+30+i*96;cover+=box(x,gy-h,43,h,blue,5)+number(x+21,gy+34,g.label,21,sub,550,'middle');});
 cover+=enter(txt(989,807,'六折均低于 5%，需要核查真实终点。',28,blue,650),t,b.sparse);
 return basis+group(cover,1-ease(mix,0,.5))+group(paired,ease(mix,.5,.5));
}
function engine(t,b){
 let s=section(90,338,'按部署规则修正剩余寿命',true)+L(941,310,941,790,line,2);
 const xx=v=>496+v*3.59, yy=v=>611-v*1.78;
 for(const z of [-65,0,65])s+=L(xx(z),452,xx(z),739,z===0?faint:line,z===0?2:1)+number(xx(z),768,z,22,soft,500,'middle');
 for(const z of [-65,0,32.5,65])s+=L(134,yy(z),823,yy(z),z===0?faint:line,z===0?2:1)+number(124,yy(z)+7,z,22,soft,500,'end');
 s+=txt(93,416,'应用后的主修正（循环）',25,soft)+txt(826,803,'建议修正（循环）',23,soft,500,'end');
 const pts=[[-100,-65],[-65,-65],[0,0],[65,32.5],[90,32.5]].map(([a,v])=>[xx(a),yy(v)]);
 s+=traced(pts,cyan,t,b.clip,.94,'runtimeMap');
 const exampleX=xx(20), fromY=yy(0), toY=yy(10);
 s+=enter(dot(exampleX,fromY,5,amber)+txt(exampleX+19,fromY+49,'建议 +20',28,amber,650),t,b.twenty,.28);
 const applied=ease(t,b.tenValue-.13,.31),cursorY=fromY+(toY-fromY)*applied;
 s+=show(L(exampleX,fromY,exampleX,cursorY,amber,3,'4 4')+signal(exampleX,cursorY,amber,6)
  +L(exampleX,cursorY-4,exampleX+29,cursorY-45,amber,2)+txt(exampleX+38,cursorY-48,'实际 +10',30,amber,680),t,b.tenValue-.08,.21);
 const mode=ease(t,b.finger-.1,.55);
 let n=section(1001,338,'新数据：训练更新与部署对齐',true);
 n+=enter(txt(1003,437,'21 路传感器  →  工况内标准化',35,ink,640),t,b.norm);
 n+=enter(txt(1003,518,'训练梯度中的两个更新项',28,soft),t,b.both);
 n+=box(1007,564,739,22,'#294851',8)+box(1007,564,296*ease(t,b.both,.65),22,'#91AAB5',8)+box(1303,564,443*ease(t,b.deploy,.65),22,'url(#teal)',8);
 n+=enter(txt(1003,659,'原始误差  40%',35,ink,650),t,b.both)+enter(txt(1403,659,'部署项  60%',35,cyan,650),t,b.deploy);
 n+=enter(txt(1005,746,'高估与低估分别加权，限制极端样本的影响。',27,soft),t,b.tails);
 let h=section(1001,338,'稳定数据：用留出行校准',true);
 h+=txt(1004,437,'当前数据指纹 = 部署头拟合指纹',37,ink,680);
 h+=enter(txt(1006,535,'未参与神经头拟合的已释放训练行',30,soft)+txt(1006,599,'至少 512 行，最多取 16,384 行',33,cyan,650),t,b.hold);
 h+=enter(L(1008,641,1765,641,line,2)+txt(1005,709,'高估侧、低估侧截尾代价均未增加',33,ink,650),t,b.guard);
 h+=enter(txt(1007,769,'采用校准，读出修正限于 ±10 循环',26,soft),t,b.admit,.24);
 return s+group(n,1-ease(mode,0,.5),0,-4*mode)+group(h,ease(mode,.5,.5),0,4*(1-mode));
}
function ablation(t,b){
 let s=section(89,342,'同一控制器、相同释放数据、三条开发顺序')+txt(90,402,'先在每条十轮流内取最低阶段收益，再对三条流等权平均。',28,sub);
 const left=708,right=1352, yy=[517,615,714], X=v=>left+(v+2.5)*(right-left)/2.5;
 s+=txt(90,460,'训练方案',25,sub)+txt(left,460,'最低收益均值（%，越高越好）',25,sub)+txt(1510,460,'每行 NASA 代价 ↓',25,sub);
 for(const n of [-2.5,-2,-1.5,-1,-.5,0])s+=L(X(n),482,X(n),745,n===0?sub:rule,n===0?2:1,n===0?'6 6':'')+number(X(n),787,n,23,sub,550,'middle');
 const labels=['平方损失','仅对齐部署限幅','完整训练方案'], ons=[b.base,b.only,b.full], values=[b.baseValue,b.clipValue,b.fullValue];
 DATA.ablation.forEach((r,j)=>{let y=yy[j],p=ease(t,ons[j]-.10,.67),px=X(-2.5+(r.floor+2.5)*p),c=j===2?blue:j===1?rust:sub;
 s+=txt(90,y+13,labels[j],36,pen,650)+L(87,y+43,583,y+43,rule,1);
 s+=capAt(L(left,y,px,y,c,3)+dot(px,y,9,c)+group(number(X(r.floor),y-18,format(r.floor)+'%',29,c,680,'middle'),ease(t,values[j]-.12,.27))+number(1570,y+13,Math.round(r.nasa).toLocaleString('en-US'),41,c,650),t,ons[j]);
 });
 s+=enter(txt(93,797,'完整方案较平方损失提高 '+format(DATA.ablation[2].floor-DATA.ablation[0].floor)+' 个百分点',28,blue,650),t,b.fullValue+.12,.31);
 return s;
}
function gate(t,b){
 let s=section(91,337,'同批公开样本复测',true)+section(713,337,'准入判据',true)+section(1324,337,'发布与留痕',true);
 [91,713,1324].forEach((x,i)=>{s+=L(x,365,x+(i===2?491:493),365,line,2);});
 const arms=[[146,472],[436,472]],join=[291,573];s+=enter(txt(146,441,'候选模型',29,ink,660,'middle')+txt(436,441,'当前模型',29,ink,660,'middle'),t,b.both);
 for(let j=0;j<2;j++){
  const [x,y]=arms[j],col=j?soft:cyan;
  const p=ease(t,b.sample-.2,.9);
  s+=linePoints([[x,y],[x,y+32],join],'#385865',2);
  if(p>0){const xq=x+(join[0]-x)*p,yq=y+32+(join[1]-y-32)*p;s+=lightLine([[x,y],[x,y+32],[xq,yq]],col,2);}
 }
 s+=dot(join[0],join[1],7,cyan)+enter(txt(291,645,'相同样本、相同指标',33,ink,640,'middle'),t,b.sample);
 s+=enter(txt(92,737,'总体指标 + 分组收益',30,cyan,620)+txt(93,782,'宿主主指标有效时采用宿主实测值',24,soft),t,b.main);
 s+=enter(txt(715,440,'整体改善',33,ink,680)+txt(715,490,'薄弱组回落须在容许范围内',27,soft),t,b.main);
 s+=enter(txt(716,561,'或',24,soft,550)+L(773,553,1188,553,line,2)+txt(715,629,'薄弱组收益明显改善',31,ink,660)+txt(715,680,'整体退步须在严格容差内',27,soft),t,b.floor+.52);
 s+=enter(txt(715,773,'再检查记忆回退等适用约束',28,cyan,650),t,b.probe);
 s+=enter(txt(1325,439,'千问建议',28,soft)+txt(1325,493,'采用候选 / 保留当前',33,ink,650),t,b.candidate);
 s+=enter(txt(1325,553,'或选择授权历史模型',31,ink,650),t,b.hist);
 s+=enter(txt(1326,612,'历史产物须经当轮复测',26,amber,630),t,b.retest);
 s+=enter(box(1324,656,491,93,'#164540',12)+txt(1568,716,'程序核验后执行',34,cyan,680,'middle'),t,b.fall);
 s+=enter(txt(1325,801,'未通过则保留当前',24,soft),t,b.fallback);
 s+=enter(txt(1550,801,'· 保存裁决记录',24,soft),t,b.log,.23);
 return s;
}
function outcomes(t,b){
 let s=section(89,341,'同阶段试运行  /  每组 40 次控制调用',true);
 const a=DATA.endpoints.before.C,d=DATA.endpoints.after.C;
 function plot(x,title,unit,v1,v2,max,j,on){
 const width=661,bx=x+136,yy=514,rr=1-v2/v1;let o=txt(x,424,title,37,ink,670)+txt(x,470,unit,23,soft)+L(bx,489,bx,653,faint,1.8);
 [[v1,'对照',soft],[v2,'模型',cyan]].forEach(([n,lab,col],k)=>{const y=yy+k*84,p=ease(t,on-.08+k*.11,.78);
 o+=txt(x,y+22,lab,28,col,600)+box(bx,y,width*.72*n/max*p,26,col,5)+capAt(number(bx+width*.72*n/max+14,y+24,format(n,3),29,col,670),t,on+k*.11+.54,.29);
 });
 o+=enter(number(x,747,'−'+(100*rr).toFixed(2)+'%',69,cyan,700),t,j===0?b.down:b.big);return o;}
 s+=plot(91,'均方根误差','单位：循环，越低越好',a.rmse,d.rmse,60,0,b.rmse);
 s+=L(939,375,939,768,line,2)+plot(1009,'NASA 指数总代价','单位：亿，越低越好',a.nasa_score/1e8,d.nasa_score/1e8,550,1,b.nasa);
 s+=enter(txt(91,805,'气体 Macro-F1：0.886405 持平      轴承 RMSE：331.534 分钟持平',28,soft),t,b.tie);
 return s;
}
const draw=[opening,planning,gas,bearing,engine,gate,ablation,outcomes];
function content(i,t){if(i===0)return opening(t,SCORE[0].beat);const m=isDark(i)?darkMode:lightMode;
 let layout=brand(i,m)+draw[i](t,SCORE[i].beat)+footer(i,m);
 if(i===7)layout+=enter(txt(1829,904,'诊断  →  训练  →  复测  →  决策留痕',25,cyan,650,'end'),t,SCORE[i].beat.rec-.65);
 return layout;}
// Titles cross in the gap between spoken sentences. Only the backgrounds overlap.
const transitions=STARTS.slice(1).map((cut,index)=>{
 const cutMs=cut*1000/FPS;
 const first=CUES.findIndex(cue=>cue.startMs>=cutMs);
 const begin=Math.max(cut-.25*FPS, Math.ceil(CUES[first-1].endMs*FPS/1000));
 const end=Math.min(cut+.20*FPS, Math.floor(CUES[first].startMs*FPS/1000));
 return {index:index+1, begin, end, middle:(begin+end)/2};
});
function background(index){
 return box(0,0,W,945,isDark(index)?'url(#bg)':light);
}
export function renderFrame(frame){
 const transition=transitions.find(span=>frame>=span.begin && frame<=span.end);
 const localTime=index=>Math.max(0,(frame-STARTS[index])/FPS);
 let scene;
 if(transition){
  const {index,begin,middle,end}=transition;
  const mix=ease(frame,begin,end-begin);
  scene=background(index-1)+group(background(index),mix);
  if(frame<middle){
   scene+=group(content(index-1,localTime(index-1)),1-ease(frame,begin,middle-begin));
  }else{
   scene+=group(content(index,localTime(index)),ease(frame,middle,end-middle));
  }
 }else{
  const index=STARTS.findLastIndex(start=>start<=frame);
  scene=background(index)+content(index,localTime(index));
 }
 return '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="1920" height="1080" viewBox="0 0 1920 1080">'+gradients()+scene+subtitles(frame)+'</svg>';
}
