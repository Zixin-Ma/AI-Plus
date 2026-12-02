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
const stages=['问题','诊断','规划','训练','任务分支','发布','验证'];
function header(i){
 let s=box(0,0,W,945,'url(#bg)');
 for(let j=0;j<7;j++)s+=group(path('M 1350 '+(103+j*12)+' Q 1630 '+(1+j*5)+' 1950 '+(56+j*13),'#38606C',1),.31);
 s+=box(87,46,6,23,cyan,2)+box(99,39,6,30,cyan,2)+box(111,49,6,20,cyan,2)+txt(136,68,'智续引擎',30,ink,650)+txt(330,65,'工业模型自主续训与安全发布',24,soft);
 s+=txt(1830,65,'北京交通大学  /  别让模型飘了',24,soft,550,'end')+L(88,97,1831,97,line);
 s+=txt(90,158,stages[i],30,cyan,650)+txt(88,244,SCORE[i].title,60,ink,720);
 return s;
}
function rail(i){
 let s=L(88,841,1832,841,line,1);const x=[96,334,585,838,1100,1420,1686];
 stages.forEach((v,j)=>{s+=dot(x[j],894,j===i?8:4,j<=i?cyan:faint)+txt(x[j]+21,905,v,26,j===i?ink:soft,j===i?700:460);if(j<6)s+=L(x[j]+(j===4?155:98),894,x[j+1]-30,894,j<i?'#477D7F':line,1.6);});return s;
}
function captions(f){
 const t=f*1000/FPS,c=CUES.find((v,j)=>v.startMs<=t && t<(CUES[j+1]&&CUES[j+1].startMs-v.endMs<120?CUES[j+1].startMs:v.endMs));
 return box(0,945,1920,135,'#07131D')+L(87,945,1832,945,line,1)+(c?txt(960,1029,c.text,44,ink,550,'middle'):'')+box(0,1075,1920,5,'#1B353F')+box(0,1075,1920*f/(DURATION-1),5,'url(#teal)');
}
function intro(t,b,hero){
 const z=1+.045*ease(t,0,12);let s=box(0,0,1920,945,deep);
 if(hero)s+='<image x="'+fl(1920*(1-z)*.74)+'" y="'+fl(-58-48*(z-1))+'" width="'+fl(1920*z)+'" height="'+fl(1080*z)+'" preserveAspectRatio="xMidYMid slice" xlink:href="'+hero+'"/>';
 s+=box(0,0,1920,945,'url(#wash)')+txt(88,84,'北京交通大学  /  别让模型飘了',26,soft,600)+L(88,112,602,112,'#588184',2)+txt(1818,82,'发动机剖面示意',22,'#CBD8DA',500,'end');
 s+=txt(83,332,'智续引擎',116,ink,760)+txt(89,432,'当工况改变，',63,ink,650)+txt(89,516,'谁能接班？',74,cyan,720);
 const scan=ease(t,b.high-.2,2.0);
 if(scan>0&&scan<1){
  const fade=Math.sin(Math.PI*scan),cx=1510,cy=510,rx=207,ry=259,phi=-1.35+scan*4.9;
  s+=group('<ellipse cx="1510" cy="510" rx="207" ry="259" fill="none" stroke="#92DDD1" stroke-width="2" stroke-dasharray="10 11"/>',.42*fade);
  s+=group(signal(cx+rx*Math.cos(phi),cy+ry*Math.sin(phi),cyan,5),fade);
 }
 s+=enter(L(93,610,183,610,amber,4)+txt(91,692,'寿命高估，检修可能推迟',36,ink,600),t,b.high);
 const phase=ease(t,b.switch,2.7);if(phase>0&&phase<1){const x=993+699*phase;s+=group(L(x,180,x,785,cyan,2)+box(x-7,184,14,596,cyan,4),.13*Math.sin(Math.PI*phase));}
 const delay=ease(t,b.late-.60,.66)*(1-ease(t,b.train-.52,.38));
 const travel=ease(t,b.late-.35,.72);
 s+=group(L(98,760,628,760,'#577277',2)+L(223,760,223+258*travel,760,amber,3)+dot(223,760,6,cyan)+dot(223+258*travel,760,6,amber)+txt(223,807,'实际失效时点',24,soft,550,'middle')+txt(483,807,'预测失效时点',24,amber,550,'middle'),delay);
 s+=enter(chip(91,761,200,'怎样更新','#164843',cyan),t,b.train)+enter(chip(309,761,200,'能否发布','#463C32',amber),t,b.release);return s;
}
function diagnosis(t,b){
 let s=txt(93,337,'同一批已释放样本',34,ink,650)+txt(1130,338,'按发动机工况分组',34,ink,650)+txt(1803,338,'同批样本',24,soft,500,'end');
 s+=L(1035,306,1035,767,line,2);
 const origin=[237,554],fork=[451,554];
 s+=dot(...origin,67,'#102D39','#375D64',2)+dot(...origin,49,'none','#446871',1)+txt(237,565,'样本',31,ink,650,'middle');
 const tracks=[[fork,[550,447],[693,447]],[fork,[550,661],[693,661]]];
 s+=L(305,554,451,554,line,3)+lightLine([[305,554],fork],cyan,2);
 tracks.forEach((pts,j)=>{s+=linePoints(pts,line,3);const on=j?b.now:b.fixed;const p=ease(t,on,.77);
 s+=clip(lightLine(pts,j?cyan:'#93BFCD',3),'ref'+j,444,381,260*p,354);
 const X=451+242*p,Y=554+(j?1:-1)*107*Math.min(1,p*2.25);
 s+=show(signal(X,Y,j?cyan:'#93BFCD',5),t,on);
 });
 s+=enter(txt(711,446,'静态参照模型',33,ink,650)+txt(712,488,'衡量长期收益',25,soft),t,b.fixed)+enter(txt(711,661,'当前模型',33,cyan,650)+txt(712,703,'衡量本轮更新价值',25,soft),t,b.now);
 const x=1296,w=414;const xx=v=>x+w*v/60;
 s+=txt(1128,398,'公开复测 · 发动机第三轮当前模型',25,soft,550)+txt(1128,451,'RMSE（循环，越低越好）',26,soft,600);
 for(const z of [0,20,40,60]){s+=L(xx(z),484,xx(z),672,line,1)+number(xx(z),708,z,23,soft,500,'middle');}
 const row=(yy,name,value,on,col)=>txt(1128,yy+23,name,26,soft,550)+box(x,yy,w*value/60*ease(t,on,.76),28,col,5)+enter(number(xx(value)+12,yy+24,value.toFixed(3),28,col,650),t,on);
 s+=row(513,'整体',47.437,b.groups,'#A7C4CB')+row(610,'最差工况',51.021,b.bad,amber);
 s+=enter(txt(1128,768,'分组后，最差工况误差高于整体',26,ink,600),t,b.avg);
 return s;
}
function planner(t,b){
 const xx=[216,647,1113,1614],y=484,nodes=['诊断摘要','通义千问','小模型续训','候选模型'],on=[0,b.plan,b.small,b.candidate];
 let s=txt(94,335,'从误差证据到可复测的候选',34,soft,600);
 for(let j=0;j<3;j++){const a=xx[j]+68,z=xx[j+1]-72;s+=L(a,y,z,y,line,3);const p=ease(t,on[j+1]-.28,.73);s+=L(a,y,a+(z-a)*p,y,cyan,3);
 if(p>0&&p<1)s+=signal(a+(z-a)*p,y,cyan,6);}
 xx.forEach((x,j)=>{const a=ease(t,on[j],.55);s+=dot(x,y,56,'#102936','#42616E',2)+dot(x,y,43,'none',j===1?amber:cyan,1.5);
 const clr=j===1?amber:cyan;
 const spin=ease(t,on[j]-.18,1.45);
 if(spin>0&&spin<1){
  const phase=-2.35+spin*4.8,radius=69,dx=x+radius*Math.cos(phase),dy=y+radius*Math.sin(phase);
  s+=group(dot(dx,dy,11,clr),.13)+dot(dx,dy,4.2,clr);
 }
 if(j===0){for(let k=0;k<3;k++)s+=L(x-18,y-12+k*12,x+18-4*k,y-12+k*12,clr,3);}
 if(j===1)s+=linePoints([[x,y-21],[x+20,y],[x,y+21],[x-20,y],[x,y-21]],clr,3)+dot(x,y,4,clr);
 if(j===2){for(let k=0;k<3;k++)s+=path('M'+(x-18)+' '+(y-12+9*k)+'l18 -9 18 9 -18 9 z',clr,2);}
 if(j===3)s+=box(x-15,y-19,29,38,'none',3,clr,2)+L(x-8,y-1,x+8,y-1,clr);
 s+=group(dot(x,y,65,'none',clr,2),a*.78)+txt(x,y+116,nodes[j],35,j===1?amber:ink,650,'middle');});
 s+=L(90,651,1830,651,line,1);
 s+=enter(txt(98,737,'允许的动作',27,soft)+txt(274,741,'重新拟合寿命修正层',38,ink,650),t,b.fit);
 s+=enter(txt(760,737,'学习率',27,soft)+chip(889,698,159,'半档','#4E3D2D',amber),t,b.half);
 s+=enter(txt(1126,737,'训练起点',27,soft)+txt(1284,741,'当前模型检查点',38,cyan,650),t,b.ckpt);
 return s;
}
function mapping(t,b){
 let s=txt(92,337,'同一次寿命修正',35,ink,650)+txt(785,337,'部署映射示意',24,soft,500,'end')+L(899,305,899,774,line,2)+txt(971,337,'训练时同时计算两项误差',35,ink,650);
 const x=128,end=780,yy=[498,669];const px=n=>x+(end-x)*n/25;
 for(let j=0;j<2;j++){
 s+=txt(x,yy[j]-65,j?'部署实际采用':'模型建议',30,soft,600)+L(x,yy[j],end,yy[j],line,3);
 for(let v=0;v<=25;v+=5){s+=L(px(v),yy[j]-7,px(v),yy[j]+10,faint,1.5)+number(px(v),yy[j]+40,v,21,soft,500,'middle');}
 const val=j?10:20,on=j?b.ten:b.twenty,p=ease(t,on-.14,.68),loc=px(val*p);const col=j?cyan:amber;
 s+=L(x,yy[j],loc,yy[j],col,5)+show(signal(loc,yy[j],col),t,on)+enter(number(px(val),yy[j]-25,'+'+val,42,col,700,'middle'),t,on);
 }
 const a=px(20),d=px(10),p=ease(t,b.deploy,.65);
 s+=clip(path('M'+a+' 522 C'+a+' 595 '+d+' 556 '+d+' 642',faint,2,'none','5 9'),'project',x,515,end-x,139*p);
 s+=txt(780,768,'增加的寿命（循环）',25,soft,500,'end');
 s+=enter(txt(973,444,'建议 +20',48,amber,680)+arrow(1216,426,1332,soft)+txt(1370,444,'生效 +10',48,cyan,680),t,b.ten);
 s+=enter(txt(974,532,'损失项权重',26,soft)+box(974,567,767,27,'#29464E',9),t,b.both);
 const mix=ease(t,b.sixty-.25,.65);
 s+=box(974,567,307*mix,27,'#B2C8D0',8)+box(1281,567,460*mix,27,'url(#teal)',8);
 s+=enter(txt(974,656,'原始修正  40%',35,ink,650)+txt(1403,656,'实际修正  60%',35,cyan,650),t,b.sixty);
 s+=enter(txt(975,749,'高估和低估两侧的大误差均加权',29,soft),t,b.tail);
 return s;
}
function branches(t,b){
 let s='';const p=ease(t,b.bearing-.1,.53);
 let a=txt(94,338,'气体识别  /  六类证据',35,ink,680)+txt(1829,338,'六类相对得分 · 机理示意',25,soft,500,'end');
 const vals=[.23,.46,.94,.3,.42,.2],alt=[.18,.24,.2,.39,.28,.97];const change=ease(t,b.clash,.78);
 for(let j=0;j<6;j++){let x=380+j*110;a+=txt(x+32,410,'类 '+(j+1),24,soft,500,'middle');
 for(let k=0;k<2;k++){let y=457+140*k,mag=k?vals[j]*(1-change)+alt[j]*change:vals[j],on=k?b.dyn:b.raw;
 let h=79*mag*ease(t,on+.035*j,.46);a+=box(x,y,63,79,'#213D49',6)+box(x,y+79-h,63,h,k&&change>.55&&j===5?amber:j===2&&(!k||change<.55)?cyan:'#7BA3AC',5);}}
 a+=txt(96,507,'原始响应',32,ink,650)+txt(96,646,'变化趋势',32,ink,650)+L(1071,388,1071,752,line,2);
 a+=txt(1140,443,'动力学证据权重',36,ink,680)+number(1128,616,(1-.3*ease(t,b.lower,.65)).toFixed(2),109,cyan,700)+txt(1141,694,'同向保留，冲突时降低',30,soft)+txt(1141,750,'示意取权重上下限  0.70–1.00',26,soft);
 let h=txt(94,338,'轴承寿命  /  末端证据',35,ink,680)+txt(1829,338,'观测轨迹示意',25,soft,500,'end');
 const xx=135,ww=675;
 for(let k=0;k<2;k++){let yy=460+k*160,end=k?1:.60;h+=txt(xx,yy-33,k?'观测到失效终点':'记录提前结束',29,k?cyan:soft,600)+L(xx,yy+73,xx+ww,yy+73,line,2);
 const pts=Array.from({length:91},(_,j)=>{let u=j/90*end;return[xx+ww*u,yy+52-u*53+5*Math.sin(75*u)+3*Math.sin(43*u)]});const c=k?cyan:amber;
 let anim=ease(t,k?b.end:b.cut,.8);h+=clip(lightLine(pts,c,3),'life'+k,xx-4,yy-20,(ww*end+9)*anim,110)+show(dot(pts[90][0],pts[90][1],7,c),t,(k?b.end:b.cut)+.68);}
 h+=L(899,385,899,763,line,2)+txt(965,443,'启用寿命校正',37,ink,690)+enter(txt(965,533,'常规：近末端样本占比 ≥ 5%',30,soft,600),t,b.end)+enter(txt(965,616,'稀疏时：近末端 ≥ 12 条且占比 ≥ 2.5%',30,soft,600)+txt(965,670,'并观察到 ≥ 3 种真实零寿命双轴频带指纹',29,cyan,650),t,b.enough);
 a+=txt(96,766,'柱高表示各类别的相对支持程度，数值为机理示意。',25,soft);
 h+=txt(135,768,'横向为观测时间，曲线为振动信号示意。',25,soft);
 return group(a,1-p,0,-5*p)+group(h,p,0,5*(1-p));
}
function gate(t,b){
 const p=ease(t,b.four-.08,.53);
 let a=txt(94,342,'发动机 · 第三轮',35,cyan,690)+txt(840,341,'公开复测记录',26,soft,500,'end');
 a+=txt(96,442,'指标（循环，越低越好）',25,soft)+txt(538,442,'当前模型',26,soft,550,'middle')+txt(901,442,'候选模型',26,soft,550,'middle')+L(93,465,1038,465,line,2);
 const row=(y,name,left,right,on)=>enter(txt(96,y,name,31,ink,600)+number(539,y,left,45,soft,650,'middle')+arrow(676,y-12,735,faint)+number(900,y,right,45,cyan,680,'middle'),t,on);
 a+=row(554,'整体 RMSE','47.437','47.301',b.overall)+row(692,'最差工况 RMSE','51.021','50.872',b.worst);
 const lock=ease(t,b.batch,.70)*(1-ease(t,b.worst-.14,.43));
 a+=group(txt(1141,500,'当前模型',28,soft,650)+txt(1496,500,'候选模型',28,cyan,650)+lightLine([[1198,525],[1276,568],[1366,568]],'#89B5C2',2)+lightLine([[1560,525],[1484,568],[1366,568]],cyan,2)+dot(1366,568,8,cyan)+txt(1366,634,'同一批公开样本',31,ink,650,'middle'),lock);
 a+=txt(1139,402,'发布裁决',31,soft,600)+enter(txt(1137,514,'整体与薄弱工况',45,ink,680)+txt(1137,581,'同时改善',48,ink,680),t,b.worst);
 a+=enter(chip(1140,668,376,'采纳候选模型','#174B45',cyan),t,b.approve,.29);
 let h=txt(94,342,'发动机 · 第四轮',35,amber,690)+txt(840,341,'公开复测记录',26,soft,500,'end')+txt(96,443,'当轮整体 RMSE（循环，越低越好）',28,soft)+L(93,465,1038,465,line,2);
 h+=enter(txt(96,563,'当前模型',34,ink,650)+number(661,563,'47.292',52,cyan,680),t,b.four)+enter(txt(96,688,'获授权的历史模型',34,ink,650)+number(661,688,'47.426',52,amber,680),t,b.retest);
 h+=txt(1139,402,'发布裁决',31,soft,600)+enter(txt(1138,513,'千问建议回退',45,ink,680),t,b.history)+enter(txt(1138,589,'复测未过门槛',36,amber,650),t,b.block)+enter(chip(1140,669,376,'保留当前模型','#174B45',cyan),t,b.keep,.3);
 return L(1079,310,1079,777,line,2)+group(a,1-p)+group(h,p);
}
function results(t,b){
 const p=ease(t,b.platform-.1,.53);
 let a=txt(1826,337,'项目报告 · 表 13',23,soft,550,'end')+txt(94,340,'固定控制器的机制对照',36,ink,680)+txt(94,417,'各实验流最低收益均值',44,ink,680);
 a+=enter(txt(95,494,'同数据、同控制器、同十轮训练预算',28,soft),t,b.budget);
 a+=enter(number(88,665,'+1.67',89,cyan,700)+txt(405,655,'个百分点',34,cyan,650),t,b.after);
 const x=v=>1008+(v+2.5)*290,yy=563;
 a+=show(L(x(-2.5),yy,x(0),yy,line,4)+L(x(0),410,x(0),706,soft,2,'6 9')+txt(x(0),753,'零收益',24,soft,550,'middle'),t,b.min);
 a+=enter(signal(x(-2.1),yy,'#A7C4CB')+number(x(-2.1),506,'−2.10%',45,ink,680,'middle')+txt(x(-2.1),647,'对照模型',28,soft,550,'middle'),t,b.before);
 const z=x(-2.10)+(x(-.43)-x(-2.10))*ease(t,b.after-.4,.7);
 a+=show(lightLine([[x(-2.1),yy],[z,yy]],cyan,3)+dot(z,yy,9,cyan),t,b.after-.4)+enter(number(x(-.43),506,'−0.43%',45,cyan,700,'middle')+txt(x(-.43),647,'我们的模型',28,cyan,600,'middle'),t,b.after);
 let h=txt(1826,337,'项目报告 · 表 11',23,soft,550,'end')+txt(94,340,'同阶段平台试运行',36,ink,680)+txt(94,423,'发动机 NASA 指数总代价',44,ink,680);
 h+=enter(txt(96,502,'每组 40 次控制模型调用',29,soft),t,b.calls);
 h+=enter(number(86,669,'−50.07%',92,cyan,700),t,b.half);
 h+=enter(txt(98,748,'气体与轴承的终点指标持平',29,soft),t,b.tie);
 const bx=1160,bw=540;h+=txt(961,430,'总代价（亿，越低越好）',26,soft)+L(bx,469,bx,681,line,2);
 const bars=(y,label,value,col,on)=>enter(txt(951,y+26,label,29,ink,650),t,on)+box(bx,y,bw*value/502.522*ease(t,on,.70),34,col,6)+enter(number(bx,y+81,value.toFixed(3),32,col,670),t,on+.10);
 h+=bars(490,'对照模型',502.522,'#A8C0C9',b.cost-.62)+bars(626,'我们的模型',250.931,cyan,b.cost+.05);
 return group(a,1-p)+group(h,p);
}
const fn=[intro,diagnosis,planner,mapping,branches,gate,results];
function scene(i,t,hero){return i===0?intro(t,SCORE[i].beat,hero):header(i)+fn[i](t,SCORE[i].beat)+rail(i);}
export function renderFrame(frame,hero=''){
 const i=STARTS.findLastIndex(n=>n<=frame);
 const boundary=STARTS.findIndex((n,k)=>k>0&&frame>=n-7&&frame<n+7);
 let s;
 if(boundary<0)s=scene(i,(frame-STARTS[i])/FPS,hero);
 else{const k=boundary,t=(frame-STARTS[k])/FPS,p=ease(frame,STARTS[k]-7,14);
 s=scene(k-1,(frame-STARTS[k-1])/FPS,hero)+group(scene(k,Math.max(t,0),hero),p);}
 return '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="1920" height="1080" viewBox="0 0 1920 1080">'+gradients()+s+captions(frame)+'</svg>';
}
