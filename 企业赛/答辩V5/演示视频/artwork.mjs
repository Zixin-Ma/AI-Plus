import {BEATS} from './beats.mjs';
// Shared, resolution-independent artwork for the narrated film.
export const FPS = 30;
export const DURATION = 4890;
export const STARTS = [0,385,1036,1632,2221,2889,3674,4326];
const P={paper:'#F6F4EC',white:'#FFFDF6',ink:'#142F39',sub:'#49616A',line:'#CFD6CB',teal:'#007F70',mint:'#A5E4BF',pale:'#DCEEE3',gold:'#AC5B1A',sand:'#F5E4CA',gray:'#708D99',light:'#E4EBE6',deep:'#0B242C'};
const sans='Noto Sans CJK SC, Noto Sans CJK JP, sans-serif';
const number='DejaVu Sans, Noto Sans CJK SC, sans-serif';
const cap=(x,a=0,b=1)=>Math.min(b,Math.max(a,x));
const anim=(t,on,span=.45)=>{let a=cap((t-on)/span);return a*a*(3-2*a)};
const esc=x=>String(x).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
const fmt=x=>Math.round(x*100)/100;
function txt(x,y,value,size=34,color=P.ink,weight=500,anchor='start',family=sans){return '<text x="'+x+'" y="'+y+'" font-family="'+family+'" font-weight="'+weight+'" font-size="'+size+'" text-anchor="'+anchor+'" fill="'+color+'">'+esc(value)+'</text>'}
function num(x,y,v,sz,col=P.ink,w=650,anc='start'){return txt(x,y,v,sz,col,w,anc,number)}
function rect(x,y,w,h,fill,r=0,stroke='',sw=1){return '<rect x="'+fmt(x)+'" y="'+fmt(y)+'" width="'+fmt(Math.max(0,w))+'" height="'+fmt(Math.max(0,h))+'" rx="'+r+'" fill="'+fill+'"'+(stroke?' stroke="'+stroke+'" stroke-width="'+sw+'"':'')+'/>'}
function path(d,c,w=3,fill='none',dash=''){return '<path d="'+d+'" fill="'+fill+'" stroke="'+c+'" stroke-width="'+w+'" stroke-linecap="round" stroke-linejoin="round"'+(dash?' stroke-dasharray="'+dash+'"':'')+'/>'}
function ln(x,y,X,Y,c=P.line,w=2,d=''){return path('M'+fmt(x)+' '+fmt(y)+' L'+fmt(X)+' '+fmt(Y),c,w,'none',d)}
function dot(x,y,r,c,stroke='',sw=2){return '<circle cx="'+fmt(x)+'" cy="'+fmt(y)+'" r="'+fmt(r)+'" fill="'+c+'"'+(stroke?' stroke="'+stroke+'" stroke-width="'+sw+'"':'')+'/>'}
function group(s,opacity=1,dy=0){if(opacity<=0)return '';return '<g opacity="'+fmt(opacity)+'" transform="translate(0 '+fmt(dy)+')">'+s+'</g>'}
function reveal(s,t,on,span=.48){const v=anim(t,on,span);return group(s,v,(1-v)*12)}
function poly(points,c,w=4,d=''){return path(points.map(([x,y],i)=>(i?'L':'M')+fmt(x)+' '+fmt(y)).join(' '),c,w,'none',d)}
function arrow(x,y,X,Y,c=P.teal,w=4){const ang=Math.atan2(Y-y,X-x),d=12;return ln(x,y,X,Y,c,w)+poly([[X-d*Math.cos(ang-.54),Y-d*Math.sin(ang-.54)],[X,Y],[X-d*Math.cos(ang+.54),Y-d*Math.sin(ang+.54)]],c,w)}
function pill(x,y,w,label,bg=P.pale,col=P.teal){return rect(x,y,w,45,bg,22)+txt(x+w/2,y+31,label,24,col,650,'middle')}
function panel(x,y,w,h,fill=P.white){return rect(x,y,w,h,fill,22,P.line,2)}
function logo(x,y,light=false){let c=light?P.mint:P.teal;return [10,22,34,16].map((h,i)=>rect(x+9*i,y+35-h,5,h,c,2)).join('')}
function label(x,y,s,c=P.sub){return txt(x,y,s,26,c,600)}
const D = {surface:'#133F46', muted:'#B8D3CD', white:'#F5FAED', rule:'#45686A', amber:'#FFD49D', mint:'#A2E8BA'};
const defs='<defs><linearGradient id="night" x2="1" y2="1" gradientUnits="objectBoundingBox"><stop stop-color="#102F39"/><stop offset="1" stop-color="#17534F"/></linearGradient><linearGradient id="field" x2="1" y2=".3"><stop stop-color="#FAF8F0"/><stop offset="1" stop-color="#EDF2E9"/></linearGradient><linearGradient id="meter"><stop stop-color="#458D87"/><stop offset="1" stop-color="#9BE6B9"/></linearGradient></defs>';
const night='url(#night)';
const paper='url(#field)';
const titles=['','先找出误差出现在哪一组','把诊断变成有限的训练动作','气体识别怎样融合两路证据？','观测轨迹真的到达寿命终点了吗？','让训练学到部署时生效的修正','候选模型能安全替换当前模型吗？','这些设计带来了什么？'];
const sections=['','分组诊断','受控续训','任务机制   /   气体识别','任务机制   /   轴承寿命','任务机制   /   发动机寿命','公开复测与发布','对照实验'];
const routes=[0,0,1,2,2,2,3,4];
const grid=(x,y,w,h,n,m,color)=>Array.from({length:n+1},(_,i)=>ln(x+i*w/n,y,x+i*w/n,y+h,color,1)).join('')+Array.from({length:m+1},(_,i)=>ln(x,y+i*h/m,x+w,y+i*h/m,color,1)).join('');
const enter=(s,t,on,d=.37)=>reveal(s,t,on-Math.min(.10,d*.32),d);
const fade=(s,t,on,d=.38)=>group(s,anim(t,on-Math.min(.09,d*.30),d));
function sweep(x,y,w,h,progress,s,id){
 if(progress<=0)return '';if(progress>=1)return s;
 return '<defs><clipPath id="'+id+'">'+rect(x,y,w*progress,h,'white')+'</clipPath></defs><g clip-path="url(#'+id+')">'+s+'</g>';
}
function stageRail(i,t){
 const xx=[101,455,812,1220,1582], names=['分组诊断','受控续训','任务专用修正','实测发布','结果验证'];
 let s=ln(88,826,1832,826,P.line),here=routes[i],previous=routes[Math.max(i-1,0)];
 let cur=xx[previous]+(xx[here]-xx[previous])*anim(t,0,.57);
 for(let j=0;j<5;j++){
  if(j<4){const a=xx[j]+(j===2?232:185),b=xx[j+1]-32;s+=ln(a,876,b,876,P.line,2);if(cur>a)s+=ln(a,876,Math.min(cur,b),876,'#70A89B',3);}
  s+=dot(xx[j],876,7,j<=here?P.teal:P.paper,j<=here?P.teal:P.gray,2)+txt(xx[j]+23,888,names[j],29,j===here?P.teal:P.sub,j===here?700:500);
 }return s+dot(cur,876,14,'none',P.teal,2);
}
function chrome(){
 return logo(80,36)+txt(128,68,'智续引擎',33,P.ink,750)+ln(296,39,296,72,P.line,2)+txt(318,65,'工业模型自主续训与安全发布',26,P.sub,500)+txt(1833,65,'北京交通大学  ·  别让模型飘了',25,P.sub,550,'end')+ln(84,96,1836,96,P.line,2);
}
function heading(i){
 return rect(87,132,43,5,P.teal,2)+txt(146,145,sections[i],27,P.teal,680)+txt(84,234,titles[i],62,P.ink,750);
}
function subtitles(frame,cues){
 const t=frame*1000/FPS;
 const c=cues.find((q,i)=>{
  const next=cues[i+1];
  // Bridge sub-120 ms inter-phrase breaths while keeping every spoken onset exact.
  const end=next && next.startMs-q.endMs<120 ? next.startMs : q.endMs;
  return q.startMs<=t && t<end;
 });
 return rect(0,940,1920,140,'#0D2F37')+rect(0,940,1920,2,'#33585A')+(c?txt(960,1020,c.text,45,'#FFFDF3',550,'middle'):'')+rect(0,1075,1920,5,'#294F52')+rect(0,1075,1920*frame/(DURATION-1),5,'#8FDCB5');
}
function titleframe(t,b){
 let s=rect(0,0,1920,940,night)+logo(83,43,true)+txt(134,77,'北京交通大学',29,D.white,650)+txt(1833,77,'别让模型飘了',28,D.muted,550,'end')+ln(84,106,1835,106,D.rule);
 s+=txt(77,348,'智续引擎',135,D.white,760)+rect(87,393,91,7,D.mint,3)+txt(83,505,'工业模型自主续训',65,D.white,680)+txt(83,591,'与安全发布',65,D.white,680);
 s+=enter(pill(88,716,231,'这一轮怎么学？','#285953',D.mint),t,b.learn)+enter(pill(337,716,289,'能替换当前模型吗？','#455247',D.amber),t,b.publish);
 const x=873,y=226,w=936,h=502,bx=x+40,by=y+106,bw=w-80,bh=267;
 s+=rect(x,y,w,h,'#153D44',22,'#49716F',2)+txt(x+43,y+64,'传感器响应',36,D.white,680)+txt(x+w-41,y+60,'工况切换示意',25,D.muted,500,'end')+grid(bx,by,bw,bh,12,5,'#2E5559');
 const pts=Array.from({length:281},(_,i)=>{let u=i/280,d=cap((u-.46)/.08);return [bx+bw*u,by+bh*(.68-.36*d+.055*Math.sin(u*65)+(.026+.042*d)*Math.sin(u*157))]});
 let draw=.36+.64*anim(t,b.switch,2.55);s+=sweep(bx-6,by-7,bw+12,bh+15,draw,poly(pts,D.mint,5),'wave')+txt(bx,by+bh+56,'原工况',27,D.muted);
 s+=fade(ln(bx+.48*bw,by-8,bx+.48*bw,by+bh+14,D.amber,2.5,'7 9')+txt(bx+.52*bw,by+bh+56,'切换后的工况',27,D.amber),t,b.switch);
 return s;
}
function diagnosis(t,b){
 let s=panel(86,275,757,520)+rect(867,275,967,520,night,22);
 s+=label(128,342,'参照模型')+txt(128,398,'每轮从已释放样本开始',38,P.ink,680);
 const row=(y,a,sub,col)=>rect(131,y+9,6,74,col,3)+txt(158,y+43,a,38,P.ink,700)+txt(159,y+84,sub,26,P.sub);
 s+=enter(row(432,'静态参照模型','衡量从项目起点积累的收益',P.gray),t,b.fixed)+enter(row(567,'当前模型','衡量这次更新能带来多少改善',P.teal),t,b.current);
 s+=enter(pill(130,724,242,'形成诊断摘要'),t,b.summary,.28);
 s+=txt(916,345,'把总指标按任务拆开',38,D.white,680);
 const rows=[['气体识别','类别召回率',b.gas,6],['轴承寿命','振动幅度组',b.bearing,4],['发动机寿命','运行工况组',b.engine,6]];
 rows.forEach(([task,name,on,n],i)=>{const y=414+i*103;let cells='';for(let j=0;j<n;j++){
 const weak=i===2&&j===4;cells+=rect(1421+j*51,y,38,38,'#386268',8);
 if(weak)cells+=fade(rect(1421+j*51,y,38,38,D.amber,8),t,b.weak);
 }s+=enter(txt(917,y+30,task,32,D.white,620)+txt(1145,y+30,name,29,D.muted)+cells,t,on);});
 s+=enter(txt(917,752,'薄弱工况进入诊断摘要',29,D.amber,650),t,b.weak);
 return s;
}
function planning(t,b){
 const nodes=['诊断摘要','通义千问','小模型续训','候选模型'], xx=[86,544,1002,1460], times=[0,b.llm,b.training,b.candidate];
 let s='';
 nodes.forEach((v,i)=>{const x=xx[i],a=anim(t,times[i],.5);s+=rect(x,279,373,112,P.white,16,P.line,2)+fade(rect(x,279,373,112,i===1||i===2?night:P.pale,16),t,times[i]);
 s+=txt(x+187,350,v,36,(i===1||i===2)&&a>.52?D.white:P.ink,650,'middle');
 if(i<3){s+=arrow(x+389,335,x+439,335,P.gray,3);s+=sweep(x+387,320,59,30,anim(t,times[i+1],.5),arrow(x+389,335,x+439,335,P.teal,4),'plan'+i);}});
 s+=panel(86,429,1058,366)+panel(1168,429,665,366)+label(129,492,'可选训练动作')+label(1209,492,'训练设置');
 [['沿用修正层',b.reuse],['重新拟合修正层',b.refit],['仅更新基础网络',b.base]].forEach(([name,on],i)=>{
 const y=526+i*78;s+=enter(dot(144,y+29,7,P.teal)+txt(174,y+42,name,35,P.ink,650)+ln(130,y+64,1099,y+64,P.line,1),t,on);});
 s+=enter(txt(1211,562,'学习率',31,P.ink,650),t,b.rate)+enter(pill(1395,526,150,'半档'),t,b.half)+enter(pill(1562,526,150,'全档'),t,b.full);
 s+=enter(txt(1210,640,'从当前检查点续训',35,P.teal,680),t,b.ckpt);
 s+=enter(txt(1211,711,'相似工况可复用获批方案',28,P.sub),t,b.again)+enter(txt(1211,758,'新候选仍需公开复测',28,P.sub),t,b.test);
 return s;
}
function gas(t,b){
 let s=panel(86,275,1084,520)+rect(1193,275,640,520,night,22);
 s+=label(126,340,'同一样本的分类证据')+pill(938,303,186,'原理示意');
 const raw=[.30,.45,.94,.26,.46,.23], clash=[.24,.22,.18,.35,.28,.92];
 const change=anim(t,b.conflict,1.05);
 for(let j=0;j<6;j++){
  let x=347+j*128;
  s+=txt(x+40,404,'类 '+(j+1),25,P.sub,550,'middle');
  const drawRow=(y,v,on,clr)=>{const p=anim(t,on+.035*j,.50);
    return rect(x,y,80,94,'#E6ECE4',7)+rect(x,y+94-94*v*p,80,94*v*p,clr,6);};
  s+=drawRow(434,raw[j],b.raw,j===2?P.teal:P.gray);
  let a=raw[j]*(1-change)+clash[j]*change;
  s+=drawRow(579,a,b.dyn,j===(change>.55?5:2)?(change>.55?P.gold:P.teal):P.gray);
 }
 s+=enter(txt(126,497,'原始响应',32,P.ink,650),t,b.raw)+enter(txt(126,641,'响应动力学',32,P.ink,650),t,b.dyn);
 s+=enter(txt(127,745,'同一列对应同一类气体',28,P.sub),t,b.six);
 s+=txt(1235,345,'动力学证据权重',35,D.white,650)+txt(1236,400,'中心化余弦一致性',27,D.muted);
 const shift=anim(t,b.lower,.65),v=1-.30*shift;
 s+=enter(num(1228,570,v.toFixed(2),124,D.mint,700)+rect(1240,606,506,17,'#406565',8)+rect(1240,606,506*v,17,'url(#meter)',8),t,b.agree);
 const agree=txt(1240,694,'证据同向，保留权重',33,D.white,650),conflict=txt(1240,694,'证据分歧，降低权重',33,D.amber,650);
 s+=group(agree,anim(t,b.agree,.35)*(1-anim(t,b.conflict,.25)))+enter(conflict,t,b.conflict+.12);
 s+=enter(txt(1240,751,'保留基础预测与原始响应',26,D.muted),t,b.drift);
 return s;
}
function bearing(t,b){
 const x=143,w=668;
 let s=rect(86,275,798,520,night,22)+panel(908,275,925,520);
 s+=txt(126,343,'两种观测轨迹',36,D.white,650)+pill(653,305,179,'原理示意','#305B59',D.mint);
 function trace(y,stop,on,col,id){
  const pts=Array.from({length:91},(_,i)=>{const u=i/90*stop;return[x+w*u,y+63-58*u+4*Math.sin(40*u)+5*Math.sin(93*u)]});
  const v=anim(t,on,.95);const ex=x+w*stop;
  return ln(x,y+84,x+w,y+84,D.rule,2)+sweep(x-3,y-24,w*stop+7,129,v,poly(pts,col,4),id)+fade(dot(ex,pts[90][1],7,col),t,on+.77);
 }
 s+=enter(txt(130,414,'记录提前结束',28,D.muted),t,b.record)+trace(425,.6,b.record,D.muted,'trunc');
 s+=enter(txt(130,588,'记录含真实失效终点',28,D.mint,650),t,b.failed)+trace(601,1,b.failed,D.mint,'life');
 s+=enter(txt(815,748,'零寿命观测',25,D.mint,600,'end'),t,b.zero);
 s+=label(950,341,'启用寿命校正的证据');
 s+=enter(rect(949,378,842,91,P.light,12)+txt(976,435,'常规路径',30,P.ink,650)+txt(1172,435,'近末端样本占比 ≥ 5%',35,P.ink,650),t,b.count);
 s+=enter(txt(952,527,'占比偏低时，核验数量与多样性',31,P.teal,680),t,b.low);
 s+=enter(txt(974,592,'近末端样本 ≥ 12 条，且占比 ≥ 2.5%',32,P.ink,600),t,b.zero);
 s+=enter(txt(974,653,'真实零寿命观测 ≥ 3 种双轴频带指纹',32,P.ink,600),t,b.finger);
 s+=enter(rect(951,694,839,65,P.pale,10)+txt(977,737,'两项满足，启用寿命校正',30,P.teal,700),t,b.enable);
 return s;
}
function engine(t,b){
 let s=panel(86,275,850,520)+rect(958,275,875,520,night,22);
 s+=label(127,340,'建议修正与部署修正')+pill(706,303,181,'原理示意');
 const x=129,y=420,w=743,h=258,midX=x+w*.50,midY=y+h*.56;
 s+=grid(x,y,w,h,8,4,'#E2E6DA')+ln(x,midY,x+w,midY,P.gray,2)+ln(midX,y,midX,y+h,P.gray,2);
 s+=txt(x,398,'部署修正（循环）',24,P.sub)+txt(x+w,752,'建议修正（循环）',25,P.sub,550,'end')+txt(midX-12,midY+29,'0',22,P.sub,500,'end');
 const X=a=>midX+a*w/180,Y=a=>midY-a*h/130;
 const points=[[-90,-65],[-65,-65],[0,0],[65,32.5],[90,32.5]].map(([u,v])=>[X(u),Y(v)]);
 s+=sweep(x-4,y-4,w+8,h+70,anim(t,b.risk,1.15),poly(points,P.teal,5),'mapping');
 s+=enter(ln(X(20),midY+1,X(20),midY+13,P.gold,3)+num(X(20),midY+48,'+20',32,P.gold,680,'middle'),t,b.twenty);
 const point=anim(t,b.deploy,.65);s+=fade(ln(X(20),midY,X(20),midY+(Y(10)-midY)*point,P.gold,4,'4 6')+dot(X(20),midY+(Y(10)-midY)*point,8,P.gold),t,b.deploy);
 s+=enter(ln(X(20),Y(10),X(20)+43,Y(10)-50,P.gold,2)+num(X(20)+50,Y(10)-48,'+10',37,P.gold,700),t,b.ten);
 const blend=anim(t,b.next,.52);
 let a=txt(1002,344,'部署时真正生效的修正',36,D.white,650)+txt(1003,423,'高估剩余寿命',42,D.white,700);
 a+=enter(txt(1004,478,'可能推迟检修',31,D.amber,600),t,b.late);
 const bar=(bx,on,v,labelc,col)=>enter(num(bx,633,v,67,col,700)+txt(bx,688,labelc,29,D.muted,550),t,on);
 a+=enter(rect(1004,535,775,16,'#43666A',8),t,b.mix)+rect(1004,535,310*anim(t,b.raw,.70),16,'#98B3B4',8)+rect(1314,535,465*anim(t,b.actual,.70),16,D.mint,8);
 a+=bar(1004,b.raw,'40%','原始残差项',D.white)+bar(1390,b.actual,'60%','部署对齐项',D.mint);
 a+=enter(txt(1005,750,'高估、低估两侧的大误差均加权',28,D.muted),t,b.tails);
 let second=txt(1002,344,'决定下一次训练方式',35,D.white,650)+txt(1002,425,'比对数据与拟合指纹',44,D.white,700);
 second+=enter(ln(1003,460,1781,460,D.rule)+txt(1007,543,'数据变化',31,D.muted,600)+arrow(1218,532,1314,532,D.muted,3)+txt(1360,543,'适应新数据',36,D.white,680),t,b.different);
 second+=enter(txt(1007,645,'指纹相同',31,D.muted,600)+arrow(1218,632,1314,632,D.mint,3)+txt(1360,645,'尝试小幅校准',36,D.mint,680),t,b.same);
 second+=enter(txt(1005,749,'保留样本的两侧截尾代价均未增加才启用',27,D.muted),t,b.same+.32);
 s+=group(a,1-blend,-8*blend)+group(second,blend,8*(1-blend));
 return s;
}
function publication(t,b){
 let s=panel(86,275,1070,520)+rect(1179,275,654,520,night,22);
 s+=label(130,343,'平台日志回放')+txt(1218,343,'发布裁决',36,D.white,680);
 const blend=anim(t,b.round4,.45);
 let first=pill(902,303,204,'发动机 · 第三轮')+txt(133,426,'公开复测',35,P.ink,680)+txt(652,426,'当前模型',26,P.sub,600)+txt(907,426,'候选模型',26,P.sub,600)+ln(130,450,1110,450,P.line,2);
 const row=(y,metric,left,right,on)=>enter(txt(134,y,metric,33,P.ink,600)+num(652,y,left,44,P.sub,600)+arrow(838,y-14,892,y-14,P.gray,3)+num(907,y,right,44,P.teal,700),t,on);
 first+=row(545,'整体 RMSE','47.437','47.301',b.overall)+row(645,'最差工况 RMSE','51.021','50.872',b.worst)+txt(134,742,'单位为循环，误差越低越好',26,P.sub);
 first+=enter(txt(1218,447,'同一批公开样本',41,D.white,650),t,b.same)+enter(txt(1220,550,'整体与最差工况',33,D.muted)+txt(1220,607,'两项误差均下降',33,D.muted),t,b.fall)+enter(pill(1219,688,335,'通过准入 · 采纳候选',D.mint,'#163D3A'),t,b.accept,.27);
 let fourth=pill(902,303,204,'发动机 · 第四轮',P.sand,P.gold)+txt(133,426,'当轮整体 RMSE',35,P.ink,680)+ln(130,450,1110,450,P.line,2)+txt(135,537,'当前模型',34,P.ink,600)+num(664,538,'47.292',52,P.teal,680)+txt(937,533,'循环',28,P.sub);
 fourth+=enter(txt(134,643,'授权历史模型',34,P.ink,600)+num(664,644,'47.426',52,P.gold,680)+txt(937,638,'循环',28,P.sub),t,b.suggest);
 fourth+=txt(134,742,'历史模型在当轮样本上重新验证',26,P.sub)+enter(txt(1218,447,'千问建议回退',40,D.white,680),t,b.suggest)+enter(txt(1219,549,'历史模型未过门槛',34,D.amber,650),t,b.deny)+enter(pill(1218,610,329,'保留当前模型',D.mint,'#163D3A'),t,b.keep)+enter(txt(1218,748,'记录裁决，进入下一轮',27,D.muted),t,b.log);
 return s+group(first,1-blend,-7*blend)+group(fourth,blend,7*(1-blend));
}
function results(t,b){
 const blend=anim(t,b.system,.52);
 let s=rect(86,275,1747,520,night,22);
 let a=txt(131,347,'固定控制器的机制对照',34,D.muted,600)+txt(130,440,'各实验流最低收益均值',52,D.white,700);
 a+=enter(txt(133,507,'控制器、数据与十轮训练预算相同',29,D.muted),t,b.budget);
 a+=enter(num(128,658,'+1.67',91,D.mint,700)+txt(446,654,'个百分点',35,D.mint,650),t,b.after+.15,.37);
 const X=v=>1006+(v+2.5)*293,yy=569;
 a+=fade(ln(X(-2.5),yy,X(0),yy,D.rule,4)+ln(X(0),401,X(0),703,D.muted,2,'6 10')+txt(X(0),748,'零收益',25,D.muted,500,'middle'),t,b.floor);
 a+=enter(dot(X(-2.10),yy,11,D.muted)+num(X(-2.10),518,'−2.10%',43,D.white,600,'middle')+txt(X(-2.10),638,'对照模型',29,D.muted,550,'middle'),t,b.before);
 let place=X(-2.10)+(X(-.43)-X(-2.10))*anim(t,b.to,.62);
 a+=fade(ln(X(-2.10)+15,yy,Math.max(X(-2.10)+15,place),yy,D.mint,4)+dot(place,yy,10,D.mint),t,b.to);
 a+=enter(num(X(-.43),518,'−0.43%',43,D.mint,700,'middle')+txt(X(-.43),638,'我们的模型',29,D.mint,650,'middle'),t,b.after);
 let f=txt(130,347,'同阶段平台试运行',34,D.muted,600)+txt(129,437,'发动机 NASA 指数总代价',47,D.white,700);
 f+=enter(txt(132,503,'两组各 40 次控制调用',31,D.muted),t,b.calls);
 f+=enter(num(126,647,'−50.07%',96,D.mint,700),t,b.half,.40);
 f+=enter(txt(133,712,'气体与轴承任务的终点指标持平',28,D.muted),t,b.half+.38);
 const bx=1135,bw=468;
 f+=enter(txt(933,475,'对照模型',30,D.muted,650)+num(bx,520,'502.522 亿',32,D.white,650),t,b.model)+rect(bx,444,bw*anim(t,b.model,.69),34,'#8BAAAA',8);
 f+=enter(txt(933,633,'我们的模型',30,D.mint,650)+num(bx,679,'250.931 亿',32,D.mint,650),t,b.cost)+rect(bx,602,bw*250.931/502.522*anim(t,b.cost,.70),34,D.mint,8);
 return s+group(a,1-blend,-8*blend)+group(f,blend,8*(1-blend));
}
const paint=[titleframe,diagnosis,planning,gas,bearing,engine,publication,results];
function sceneContent(i,t){
 return heading(i)+paint[i](t,BEATS[i]);
}
function inner(i,t){
 return i===0?titleframe(t,BEATS[0]):rect(0,0,1920,940,paper)+chrome()+sceneContent(i,t)+stageRail(i,t);
}
export function renderFrame(frame,cues){
 const i=STARTS.findLastIndex(f=>f<=frame);
 const boundary=STARTS.findIndex((f,j)=>j>0&&frame>=f-7&&frame<f+7);
 let art;
 if(boundary<0){art=inner(i,(frame-STARTS[i])/FPS);}
 else{
  const k=boundary, local=(frame-STARTS[k])/FPS,oldT=(frame-STARTS[k-1])/FPS, p=anim(frame,STARTS[k]-7,14);
  if(k===1){
   // A single travelling edge carries the dark opener into the paper layout.
   art=inner(0,oldT)+sweep(0,0,1920,940,p,inner(1,Math.max(0,local)),'openerChange');
  }else{
   // Composite opaque layouts so dark panels keep their luminance where they coincide.
   const next=rect(0,0,1920,940,paper)+chrome()+sceneContent(k,Math.max(0,local));
   art=rect(0,0,1920,940,paper)+chrome()+sceneContent(k-1,oldT)+group(next,p)+stageRail(local<0?k-1:k,local<0?oldT:local);
  }
 }
 return '<svg xmlns="http://www.w3.org/2000/svg" width="1920" height="1080" viewBox="0 0 1920 1080">'+defs+art+subtitles(frame,cues)+'</svg>';
}
