import {DATA} from './evidence.mjs';
import {SCORE,CUES} from './score.mjs';
export const FPS=30;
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
const labels=['实录','诊断与规划','气体识别','轴承寿命','发动机寿命','组件消融','发布裁决','系统验证'];
const sources=['发动机第三轮公开复测 · 6 个工况','policy.diagnose / read_plan   ·   发动机第三轮训练记录','prototype.combine_gas_views   ·   11 条配对开发流，各 10 轮','bearing._lifetime_curve   ·   FEMTO 六台整机留一','engine._training_residual / _calibrate_ordinal   ·   训练设计','发动机公开增长池回放   ·   固定顺序 3、5、8，各 10 轮','contest_submission.eligible   ·   发动机第 3、4 轮公开复测','项目报告表 11   ·   企业赛同阶段平台试运行'];
const isDark=i=>[0,2,4,6,7].includes(i);
const lightMode={ink:pen,sub,accent:blue,warn:rust,line:rule,panel:white,back:light};const darkMode={ink,sub:soft,accent:cyan,warn:amber,line,panel:'#112C38',back:'url(#bg)'};
function capAt(s,t,on,d=.48){return group(s,ease(t,on-.09,d));}
function traced(points,col,t,on,len,id){
 const x=Math.min(...points.map(p=>p[0]))-6,w=Math.max(...points.map(p=>p[0]))-x+8;
 return clip(lightLine(points,col,3),id,x,250,w*ease(t,on-.05,len),570);
}
function tickbar(x,y,w,value,max,col,t,on){return box(x,y,w*value/max*ease(t,on-.10,.75),16,col,4)}
function brand(i,m){
 let s=box(0,0,W,945,m.back);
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
function opening(t,b,hero){
 let s=box(0,0,1920,945,deep);const z=1+.060*ease(t,0,12);
 if(hero)s+='<image x="'+fl(130-430*z)+'" y="'+fl(-17*z)+'" width="'+fl(1755*z)+'" height="'+fl(990*z)+'" preserveAspectRatio="xMidYMid slice" xlink:href="'+hero+'"/>';
 s+=box(0,0,1920,945,'url(#wash)')+group(box(0,0,1920,945,'#081826'),.32);
 s+=txt(86,80,'北京交通大学  /  别让模型飘了',27,ink,620)+L(87,112,834,112,'#648083',2)+txt(87,252,'工业模型自主续训',37,cyan,630);
 s+=txt(80,421,'智续引擎',127,ink,740)+txt(87,530,'两个工况退步，',58,ink,680)+txt(87,613,'为什么仍然发布？',58,ink,680);
 s+=enter(txt(90,752,'跟踪一次更新，从诊断到裁决',32,cyan,620),t,b.why);
 const scan=ease(t,b.why,1.35);
 if(scan>0&&scan<1){const pos=90+scan*730;s+=group(L(pos,805,pos+104,805,cyan,3),Math.sin(scan*Math.PI)*.78);}

 const x=1004,y=156,w=822,h=635;
 s+=box(x,y,w,h,'#0B2631',22,'#486E72',2)+txt(x+42,y+70,'发动机第三轮',42,ink,670)+txt(x+w-38,y+68,'公开复测',26,soft,500,'end')+txt(x+43,y+132,'各工况 RMSE 变化（候选 − 当前，循环）',26,soft,500);
 const zero=1537,k=390;s+=L(zero,326,zero,694,'#68818A',2,'5 8');
 DATA.groups.forEach((g,j)=>{const yy=354+j*61;const p=ease(t,b.six+j*.13,.7),v=g.delta*k*p,clr=g.delta<=0?cyan:amber;
 s+=txt(x+45,yy+9,g.label,26,soft,550)+box(zero+Math.min(v,0),yy-9,Math.abs(v),15,clr,5)+capAt(number(x+w-40,yy+9,signed(g.delta),28,clr,650,'end'),t,b.six+j*.13);});
 s+=enter(txt(x+42,751,'4 组下降',32,cyan,680),t,b.four)+enter(txt(x+293,751,'2 组上升',32,amber,680),t,b.two)+txt(x+w-35,751,'零轴左侧为改善',22,soft,550,'end');
 s+=txt(90,901,'发动机图像为场景示意',23,soft,500);return s;
}
function planning(t,b){
 let s=section(89,339,'公开诊断')+section(714,339,'有限动作规划')+section(1344,339,'小模型续训');
 const x=[92,712,1341];for(let i=0;i<3;i++)s+=L(x[i],364,x[i]+(i===2?481:510),364,rule,2);
 const on=[b.parent,b.qwen,b.steps];const y=400;
 s+=enter(txt(94,443,'初始模型',33,pen,670)+txt(310,443,'长期收益',28,sub),t,b.stat)+enter(txt(94,514,'当前模型',33,pen,670)+txt(310,514,'本轮起点',28,sub),t,b.cur);
 s+=enter(txt(94,607,'均值偏移  /  训练标准差',26,sub)+number(94,657,'sensors/12   +0.034236',28,blue,640)+number(94,704,'sensors/10   +0.034053',28,blue,640),t,b.drift);
 s+=enter(txt(94,775,'按类别、振幅或工况定位薄弱组',25,sub),t,b.weak);
 const actions=[['continue','沿用修正层',b.carry],['refit','重拟合修正层',b.refit],['adam','只更新骨干',b.adam]];
 actions.forEach(([key,name,a],i)=>{let yy=434+i*77;s+=L(720,yy+26,1215,yy+26,rule,1);
 s+=enter(number(720,yy,key,31,i===1?blue:sub,650)+txt(920,yy,name,31,pen,620),t,a);});
 s+=enter(chip(720,687,195,'复用 refit',sea,blue)+chip(927,687,171,'半档学习率',sea,blue),t,b.half);
 const run=ease(t,b.half,.9);if(run>0){
 const x=722,y=571,w=490;
 s+=group(box(x,487,5,51,blue,2),run*.85);
 s+=group(L(x,537,x+w*run,537,blue,2),.6);
 }
 s+=enter(txt(1342,452,'恢复父检查点',32,pen,650),t,b.parent)+enter(number(1337,561,'6642',65,sub,650)+arrow(1534,542,1593,blue)+number(1615,561,'6648',65,blue,700)+txt(1344,612,'Adam 步数  ·  其中 1,536 行用于骨干更新',24,sub),t,b.steps);
 s+=enter(txt(1343,743,'只提交 1 个候选',38,blue,700),t,b.single);
 [0,1].forEach(j=>{const a=j?1222:597,bb=j?1320:685;const v=ease(t,on[j+1]-.18,.7);s+=L(a,487,bb,487,rule,2)+L(a,487,a+(bb-a)*v,487,blue,3);if(v>0&&v<1)s+=signal(a+(bb-a)*v,487,blue,5);});
 return s;
}
function gas(t,b){
 let s=section(92,337,'同一次 128 维阵列观测',true)+section(1007,337,t>=b.streams?'换样本回放的最低阶段收益':'两路证据方向怎样比较？',true)+L(949,308,949,792,line,2);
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
 s+=enter(txt(1008,804,'11 流均值',26,soft)+number(1181,806,format(DATA.gasMeans[0])+'%',37,ink,650)+arrow(1346,793,1414,soft) ,t,b.first)+enter(number(1445,806,format(DATA.gasMeans[1])+'%',37,cyan,700),t,b.second);
 const measured=s;const cx=1390,cy=594,r=151;
 let compass=txt(1010,410,'中心化证据张成的平面  /  角度示意',25,soft);
 for(const v of [.36,.70,1])compass+=dot(cx,cy,r*v,'none','#365861',1);
 for(let j=0;j<12;j++){const q=j*Math.PI/6;compass+=L(cx+Math.cos(q)*r*.87,cy-Math.sin(q)*r*.87,cx+Math.cos(q)*r,cy-Math.sin(q)*r,'#50757C',1);}
 const px=cx+r*Math.cos(angle),py=cy-r*Math.sin(angle);
 compass+=show(lightLine([[cx,cy],[cx+r,cy]],'#A7BCCC',3)+txt(cx+r+17,cy+10,'R',32,ink,670),t,b.r);
 compass+=show(lightLine([[cx,cy],[px,py]],cyan,4)+signal(px,py,cyan,6)+txt(px+9,py-19,'K',32,cyan,670),t,b.k);
 if(angle>.12)compass+=show(path('M'+(cx+58)+' '+cy+'A58 58 0 0 0 '+fl(cx+58*Math.cos(angle))+' '+fl(cy-58*Math.sin(angle)),amber,3),t,b.clash);
 compass+=enter(txt(1011,792,'权重',28,soft)+number(1110,798,(.70+.30*Math.max(0,Math.cos(angle))).toFixed(2),51,cyan,700)+txt(1416,790,'c = cos θ',32,ink,600),t,b.dir);
 return leftGraphic+group(compass,1-benchBlend)+group(measured,benchBlend);
}
function bearing(t,b){
 let s=section(90,338,'启用成熟寿命校正的两条路径')+section(988,338,t>=b.six?'六台设备逐台留出':'为什么增加稀疏采样路径？')+L(932,308,932,794,rule,2);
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
 s+=enter(txt(988,815,'配对 95% 区间 [−10.21, +0.23] 分钟',22,sub),t,b.after);
 const paired=s,mix=ease(t,b.six-.15,.56);
 let cover=txt(988,410,'每折训练集的近末端占比（%）',26,sub);
 const gx=1089,gw=608,gy=717;
 [0,2.5,5].forEach(v=>{const y=gy-v*46;cover+=L(gx,y,gx+gw,y,v===5?rust:rule,v===5?2:1,v===5?'6 8':'')+number(gx-16,y+8,v,23,sub,550,'end');});
 cover+=txt(gx+gw+9,gy-5*46+6,'5%',23,rust,650);
 DATA.bearing.forEach((g,i)=>{const h=g.cover*100*46*ease(t,b.five+i*.05,.7),x=gx+30+i*96;cover+=box(x,gy-h,43,h,blue,5)+number(x+21,gy+34,g.label,21,sub,550,'middle');});
 cover+=enter(txt(989,807,'六折均低于 5%，需要核查真实终点。',28,blue,650),t,b.sparse);
 return basis+group(cover,1-mix)+group(paired,mix);
}
function engine(t,b){
 let s=section(90,338,'按部署规则修正剩余寿命',true)+L(941,310,941,790,line,2);
 const xx=v=>496+v*3.59, yy=v=>611-v*1.78;
 for(const z of [-65,0,65])s+=L(xx(z),452,xx(z),739,z===0?faint:line,z===0?2:1)+number(xx(z),768,z,22,soft,500,'middle');
 for(const z of [-65,0,32.5,65])s+=L(134,yy(z),823,yy(z),z===0?faint:line,z===0?2:1)+number(124,yy(z)+7,z,22,soft,500,'end');
 s+=txt(93,416,'应用后的主修正（循环）',25,soft)+txt(826,803,'建议修正（循环）',23,soft,500,'end');
 const pts=[[-100,-65],[-65,-65],[0,0],[65,32.5],[90,32.5]].map(([a,v])=>[xx(a),yy(v)]);
 s+=traced(pts,cyan,t,b.clip,.94,'runtimeMap')+enter(L(xx(20),yy(0),xx(20),yy(10),amber,3,'4 4')+signal(xx(20),yy(10),amber,6)+L(xx(20),yy(10)-4,xx(20)+29,yy(10)-45,amber,2)+txt(xx(20)+38,yy(10)-48,'+20 → +10',30,amber,680),t,b.twenty);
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
 h+=enter(L(1008,641,1765,641,line,2)+txt(1005,709,'高估侧、低估侧截尾代价均未增加',33,ink,650)+txt(1007,769,'采用校准，读出修正限于 ±10 循环',26,soft),t,b.guard);
 return s+group(n,1-mode,0,-6*mode)+group(h,mode,0,6*(1-mode));
}
function ablation(t,b){
 let s=section(89,342,'同一控制器、相同释放数据、三条开发顺序')+txt(90,402,'先在每条十轮流内取最低阶段收益，再对三条流等权平均。',28,sub);
 const left=708,right=1352, yy=[517,615,714], X=v=>left+(v+2.5)*(right-left)/2.5;
 s+=txt(90,460,'训练方案',25,sub)+txt(left,460,'最低收益均值（%，越高越好）',25,sub)+txt(1510,460,'每行 NASA 代价 ↓',25,sub);
 for(const n of [-2.5,-2,-1.5,-1,-.5,0])s+=L(X(n),482,X(n),745,n===0?sub:rule,n===0?2:1,n===0?'6 6':'')+number(X(n),787,n,23,sub,550,'middle');
 const labels=['平方损失','仅对齐部署限幅','完整训练方案'], ons=[b.base,b.only,b.full];
 DATA.ablation.forEach((r,j)=>{let y=yy[j],p=ease(t,ons[j]-.10,.67),px=X(-2.5+(r.floor+2.5)*p),c=j===2?blue:j===1?rust:sub;
 s+=txt(90,y+13,labels[j],36,pen,650)+L(87,y+43,583,y+43,rule,1);
 s+=capAt(L(left,y,px,y,c,3)+dot(px,y,9,c)+number(px,y-18,format(r.floor)+'%',29,c,680,'middle')+number(1570,y+13,Math.round(r.nasa).toLocaleString('en-US'),41,c,650),t,ons[j]);
 });
 s+=enter(txt(93,797,'完整方案较平方损失提高 1.67 个百分点',28,blue,650),t,b.final);
 return s;
}
function gate(t,b){
 const mix=ease(t,b.four-.1,.5);const g=DATA.third;
 let a=section(90,337,'第三轮  /  23,049 个公开样本',true)+txt(100,426,'指标（循环，越低越好）',25,soft)+txt(568,426,'当前模型',25,soft,600)+txt(894,426,'候选模型',25,soft,600)+L(93,451,1179,451,line,2);
 function row(y,title,p,q,on){return enter(txt(99,y,title,34,ink,650)+number(567,y,format(p,3),45,soft,650)+arrow(774,y-12,842,soft)+number(890,y,format(q,3),45,cyan,700),t,on);}
 a+=row(550,'整体 RMSE',g.parent[0],g.candidate[0],b.overall)+row(674,'最差工况 RMSE',g.parent[1],g.candidate[1],b.worst)+txt(99,775,'整体 RMSE 按全部样本计算；六组样本数各异。'.replace('；','，'),26,soft);
 a+=section(1257,337,'程序准入',true)+enter(txt(1257,434,'薄弱组相对静态的收益下限',26,soft,630)+number(1257,488,format(g.floor[0]*100,3)+'%  →  '+format(g.floor[1]*100,3)+'%',35,cyan,680),t,b.floor)+enter(txt(1257,552,'训练探针记忆回退',26,soft,630)+txt(1257,605,format(100*g.memory,3)+'%  <  10% 门槛',34,ink,650),t,b.memory);
 a+=enter(box(1257,639,534,91,'#1A4C48',12)+txt(1524,699,'通过  /  采纳候选',37,cyan,680,'middle'),t,b.allow);
 let h=section(90,337,'第四轮  /  当轮公开样本复测',true)+txt(98,423,'整体 RMSE（循环，越低越好）',28,soft)+L(93,451,1179,451,line,2);
 h+=txt(100,549,'当前模型',33,ink,650)+number(666,552,format(DATA.fourth.parent.score,3),49,cyan,680);
 h+=enter(txt(100,679,'获准的历史模型',33,ink,650)+number(666,682,format(DATA.fourth.history.score,3),49,amber,680),t,b.back);
 h+=section(1257,337,'程序准入',true)+enter(txt(1257,459,'千问建议回退',35,ink,650),t,b.back)+enter(txt(1257,553,'历史模型未过门槛',32,amber,650),t,b.bad)+enter(box(1257,639,534,91,'#1A4C48',12)+txt(1524,699,'保留当前模型',37,cyan,680,'middle'),t,b.keep,.31);
 return L(1199,306,1199,795,line,2)+group(a,1-mix)+group(h,mix);
}
function outcomes(t,b){
 let s=section(89,341,'同阶段试运行  /  每组 40 次控制调用',true);
 const a=DATA.endpoints.before.C,d=DATA.endpoints.after.C;
 function plot(x,title,unit,v1,v2,max,j,on){
 const width=661,bx=x+136,yy=514,rr=1-v2/v1;let o=txt(x,424,title,37,ink,670)+txt(x,470,unit,23,soft)+L(bx,489,bx,653,faint,1.8);
 [[v1,'对照',soft],[v2,'模型',cyan]].forEach(([n,lab,col],k)=>{const y=yy+k*84,p=ease(t,on-.08+k*.11,.78);
 o+=txt(x,y+22,lab,28,col,600)+box(bx,y,width*.72*n/max*p,26,col,5)+capAt(number(bx+width*.72*n/max+14,y+24,format(n,j===0?3:3),29,col,670),t,on+k*.11);
 });
 o+=enter(number(x,747,'−'+(100*rr).toFixed(2)+'%',69,cyan,700),t,j===0?b.down:b.big);return o;}
 s+=plot(91,'均方根误差','单位：循环，越低越好',a.rmse,d.rmse,60,0,b.rmse);
 s+=L(939,375,939,768,line,2)+plot(1009,'NASA 指数总代价','单位：亿，越低越好',a.nasa_score/1e8,d.nasa_score/1e8,550,1,b.nasa);
 s+=enter(txt(91,805,'气体 Macro-F1：0.886405 持平      轴承 RMSE：331.534 分钟持平',28,soft),t,b.tie);
 return s;
}
const draw=[opening,planning,gas,bearing,engine,ablation,gate,outcomes];
function content(i,t,hero){if(i===0)return opening(t,SCORE[0].beat,hero);const m=isDark(i)?darkMode:lightMode;
 let layout=brand(i,m)+draw[i](t,SCORE[i].beat)+footer(i,m);
 if(i===7)layout+=enter(txt(1829,904,'诊断  →  训练  →  复测  →  决策留痕',25,cyan,650,'end'),t,SCORE[i].beat.rec-.65);
 return layout;}
export function renderFrame(frame,hero=''){
 const i=STARTS.findLastIndex(n=>n<=frame),boundary=STARTS.findIndex((n,j)=>j>0&&frame>=n-7&&frame<n+7);
 let s;
 if(boundary<0)s=content(i,(frame-STARTS[i])/FPS,hero);
 else{const t=(frame-STARTS[boundary])/FPS,p=ease(frame,STARTS[boundary]-7,14);
 s=content(boundary-1,(frame-STARTS[boundary-1])/FPS,hero)+group(content(boundary,Math.max(0,t),hero),p);}
 return '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="1920" height="1080" viewBox="0 0 1920 1080">'+gradients()+s+subtitles(frame)+'</svg>';
}
