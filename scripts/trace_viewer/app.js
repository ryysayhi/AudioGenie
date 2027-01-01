
"use strict";
const $=id=>document.getElementById(id), DB=JSON.parse($("data").textContent), rows=DB.cases;
const esc=s=>String(s??"").replace(/[&<>"']/g,v=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[v]));
const fmt=(s,d=2)=>Number(s).toFixed(d), short=n=>+fmt(n), sec=s=>short(s)+" s", range=(a,b)=>`${short(a)}–${short(b)} s`, pad=n=>String(n).padStart(2,"0"),clock=n=>`${pad(Math.floor(n/60))}:${fmt(n%60).padStart(5,"0")}`;
const icon=(name)=>`<svg class="icon" viewBox="0 0 24 24" stroke="currentColor" stroke-linejoin="round" stroke-linecap="round" stroke-width="1.75" fill="none" aria-hidden="true">${({
down:'<path d="M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5"/>',
play:'<path fill="currentColor" d="M7 4v16l13-8z"/>',
pause:'<path d="M8 4v16m8-16v16" stroke-width="4"/>',
wave:'<path d="M2 10v4m4-8v12m4-15v18m4-12v6m4-10v14m4-9v4"/>',
alert:'<path d="M10.5 4a1.7 1.7 0 0 1 3 0l8 14a1.6 1.6 0 0 1-1.4 2.4H4A1.6 1.6 0 0 1 2.6 18zM12 9v5m0 3h.01"/>',
report:'<rect x="3" y="3" width="18" height="18" rx="4"/><path d="M7.5 16v-4m4.5 4V7m4.5 9V9"/>',
next:'<path d="m9 6 6 6-6 6"/>',json:'<path d="M8 3Q5 3 5 6v3q0 3-3 3 3 0 3 3v3q0 3 3 3m8-18q3 0 3 3v3q0 3 3 3-3 0-3 3v3q0 3-3 3"/>',
copy:'<rect x="8" y="8" width="12" height="13" rx="2"/><path d="M5 15H4a1 1 0 0 1-1-1V5a2 2 0 0 1 2-2h9a1 1 0 0 1 1 1v1"/>',
jump:'<path d="M5 19 19 5M7 5h12v12"/>',check:'<path d="m4 12 5 5L20 6"/>',
rewind:'<path d="M3 11a9 9 0 1 1 2 7M3 4v7h7"/>'
})[name]||""}</svg>`;
const titles=["输入与计划","视频音效","专家协作","生成评审","混音输出"];
const types={speech:"语音",sound_effect:"音效",music:"配乐",song:"歌曲",v2a:"视频音效",master:"总混音"};
const colors={speech:"#f4bc6e",sound_effect:"#6cdbbf",music:"#ef93c1",song:"#ffac90",v2a:"#78b7fd",master:"#bb9aff"};
const states={complete:"完整",partial:"部分完成",failed:"中断",rendered:"已生成"};
const tag=(t,k="accent")=>`<span class="tag ${k}">${esc(t)}</span>`;
const state=k=>`<span class="tag ${k}"><i class="dot"></i>${states[k]||esc(k)}</span>`;
const btn=(label,act,v="",cls="btn",extra="")=>`<button class="${cls}" data-a="${act}" data-v="${esc(v)}" ${extra}>${label}</button>`;
const js=(data)=>esc(typeof data==="string"?data:JSON.stringify(data,null,2));
const raw=(title,data)=>`<details><summary>${esc(title)}</summary><pre>${js(data)}</pre></details>`;
const table=(heads,body)=>`<div class="tbl"><table><thead><tr>${heads.map(h=>`<th>${h}</th>`).join("")}</tr></thead><tbody>${body.map(line=>`<tr>${line.map(v=>`<td>${v}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
const line=(key,value)=>`<div class="topic"><label>${esc(key)}</label><span>${esc(value)}</span></div>`;
const tabs=(arr,fn,idx)=>`<div class="tabs">${arr.map((s,i)=>btn(s,fn,i,"tab "+(i===idx?"sel":""))).join("")}</div>`;
const head=(title,info="",tools="")=>`<div class="subhead"><h2>${title}</h2><small>${info}</small><div class="spacer"></div>${tools}</div>`;
const results=c=>c.s3.results||{}, takes=c=>Object.values(results(c)).reduce((a,t)=>a+t.nodes.length-1,0);
const audioKey=k=>typeof k==="string"?(Object.hasOwn(DB.assets,k)?k:Object.hasOwn(DB.alias,k)?DB.alias[k]:undefined):undefined,urls=new Map();
const video=$("video");let c,index=0,stage=0,win=0,step=0,selected="",node=1,mode="",volume=.48,toastTimer,limit=null;
const label=id=>c.labels[id]||c.labels[id.replace(/_part\d+$/,"")]||id;
const eventLabel=id=>esc(label(id))+(/_part\d+$/.test(id)?" · "+id.split("_part").pop():"");
const placeholder=v=>(v||"").trim().toLowerCase()==="brief acoustic evidence";
function mediaURL(id){
    if(!urls.has(id)){
        const str=$(id).textContent, bytes=[];
        for(let j=0;j<str.length;j+=131072){
            const chars=atob(str.slice(j,j+131072)), part=new Uint8Array(chars.length);
            for(let i=0;i<chars.length;i++)part[i]=chars.charCodeAt(i);
            bytes.push(part);
        }
        urls.set(id,URL.createObjectURL(new Blob(bytes,{type:DB.assets[id].mime})));
    }
    return urls.get(id);
}
function notify(msg){clearTimeout(toastTimer);$("toast").textContent=msg;toastTimer=setTimeout(()=>$("toast").textContent="",3000)}
function stopPlayers(except){
    document.querySelectorAll("video,audio").forEach(el=>{if(el!==except&&!el.paused)el.pause()});
}
function audio(path,title){
    const id=audioKey(path), info=DB.assets[id];
    if(!info)return `<p class="note">未保存此段录音</p>`;
    return `<div class="audio"><div class="line"><span>${esc(title)}</span><small>${fmt(info.duration,3)} s · ${short(info.rate/1000)} kHz　${btn(icon("down"),"download",id,"inline",'title="下载 WAV" aria-label="下载 WAV"')}</small></div><audio data-key="${id}" aria-label="${esc(title)}" controls preload="metadata"></audio></div>`;
}
function initAudio(){
    $("stage").querySelectorAll("audio").forEach(el=>{
        el.src=mediaURL(el.dataset.key);el.volume=volume;
        el.addEventListener("play",()=>stopPlayers(el));
        el.addEventListener("volumechange",()=>{volume=el.volume});
        el.addEventListener("error",()=>notify("此浏览器未能解码 WAV，可用右上角下载试听。"));
    });
}
function download(url,name){
    const a=document.createElement("a");a.href=url;a.download=name;document.body.appendChild(a);a.click();a.remove();
}
function library(){
    const list=rows.map((r,i)=>{
        let group=i===0||rows[i-1].batch!==r.batch;
        const info=`<img src="${mediaURL(r.asset.thumb)}" alt=""><div><b>${esc(r.title)}</b><small>${esc(r.key)} · ${sec(r.row.duration)}</small></div><i class="dot ${r.row.status}" title="${states[r.row.status]}"></i>`;
        return (group?`<div class="sbhead">${r.row.event_counts.speech||r.row.event_counts.music?"混合音频":"纯音效"}<span>${pad(rows.filter(t=>t.batch===r.batch).length)}</span></div>`:"")+btn(info,"case",i,"entry "+(i===index?"sel":""),`aria-pressed="${i===index}"`);
    });
    $("library").innerHTML=list.join("");
    const counts=Object.keys(states).map(k=>[k,rows.filter(r=>r.row.status===k).length]).filter(x=>x[1]);
    $("summary").innerHTML=`<div><div class="line"><h4>本次运行</h4><small>${rows.length} 个案例</small></div><div class="bar">${counts.map(([k,n])=>`<span class="${k}" style="flex:${n}"></span>`).join("")}</div><div class="counter">${counts.map(([k,n])=>`<span>${states[k]} <b class="${k}">${n}</b></span>`).join("")}</div></div>`;
}
function selectCase(i,focusStage=0){
    stopPlayers();index=i;c=rows[i];stage=focusStage;win=0;step=0;limit=null;
    selected=Object.keys(results(c))[0];node=results(c)[selected]?.node||1;
    library();mode="";
    $("heading").innerHTML=`<div class="headcopy"><h1>${esc(c.title)}</h1>${state(c.row.status)}<div class="meta"><span class="mono">${esc(c.key)}</span><span>${sec(c.row.duration)}</span><span>${c.initial.length} 个计划事件</span></div></div><div class="tools">${btn(icon("json")+" 运行记录","source")}${c.asset.mp4?btn(icon("down")+" 下载成片","download",c.asset.mp4,"btn primary"):""}</div>`;
    video.poster=mediaURL(c.asset.poster);
    changeMode(c.asset.final?"final":"first",0);
    const flag=c.notes[0];
    const recheck=c.s3.group_voice_recheck;
    const provenance=recheck?`<div class="callout"><strong>仅复听已有录音</strong><span>本轮只复核 ${esc(recheck.event)} 的第 ${esc(recheck.layer)} 条分轨。规划、录音和初评来自 ${esc(recheck.source)}。</span>${btn("查看复核 "+icon("next"),"event",recheck.event,"more")}</div>`:"";
    $("flag").innerHTML=provenance+(flag?`<div class="callout ${c.row.status==="failed"?"failed":""}">${icon("alert")}<strong>${esc(flag[0])}</strong><span>${esc(flag[1])}</span>${btn("定位记录 "+icon("next"),"locate",0,"more")}</div>`:"");
    $("foot").innerHTML=`<span class="mono">${esc(c.batch)}</span>　·　离线回放　·　预览视频已转码，下载保留原始文件。${c.asset.master?"":"本次没有成片。"}`;
    $("diagnostics").innerHTML=icon("report")+" 批次诊断";
    renderStage();window.scrollTo(0,0);
    if(innerWidth<=1030)$("library").querySelector(".sel").scrollIntoView({inline:"nearest",block:"nearest"});
}
function changeMode(next,pos=video.currentTime,autoplay=false){
    if(next==="final"&&!c.asset.final)return;
    const src=mediaURL(next==="final"?c.asset.final:c.asset.first);
    const remember=mode&&!video.paused;
    stopPlayers();limit=null;mode=next;
    $("mediaError").hidden=true;
    $("modes").innerHTML=[["input","原片 · 静音"],["first","首轮音效"],["final","最终混音"]].map(([k,v])=>btn(v,"mode",k,k===mode?"active":"",k==="final"&&!c.asset.final?"disabled":"")).join("");
    video.muted=next==="input";video.volume=volume;
    if(video.src!==src)video.src=src;
    if(Number.isFinite(pos))video.currentTime=pos>=c.row.duration-.01?0:pos;
    renderTimeline();
    if(remember||autoplay)playMedia(video);else $("play").hidden=false;
}
function playMedia(el){el.play().catch(e=>{if(e.name!=="AbortError")notify("无法播放，请下载到本地后用 Chrome 或 Edge 打开。")})}
function playPosition(start,end,track){
    const next=track||(c.asset.final?"final":"first");
    if(mode!==next)changeMode(next,start,true);
    else{video.currentTime=start;playMedia(video)}
    limit=end>start?end:null;
}
function wave(id,a,b,cols){
    let samples=DB.assets[id]?.wave;if(!samples)return "";
    const l=Math.max(0,Math.floor(a*samples.length)),r=Math.min(samples.length,Math.ceil(b*samples.length));
    const n=Math.min(r-l,Math.max(4,Math.round(cols)));let d="";
    for(let i=0;i<n;i++){
        const part=samples.slice(l+Math.floor((r-l)*i/n),l+Math.floor((r-l)*(i+1)/n));
        const h=Math.max(.6,Math.sqrt(Math.max(...part)) * 4.9);
        d+=`M${i*3+1.5},${(50-h).toFixed(1)}v${(2*h).toFixed(1)}`;
    }
    return `<svg viewBox="0 0 ${3*n} 100" preserveAspectRatio="none" aria-hidden="true"><path d="${d}" fill="none" stroke="currentColor" stroke-width="1.8"/></svg>`;
}
function renderTimeline(){
    const duration=c.row.duration,layout=[],m=c.asset.master;
    function push(type,start,end,file,name,act,arg,offset=0,miss=false){
        if(end<=start)return;
        let row=layout.find(r=>r.type===type&&r.last<=start+.00001);
        if(!row){row={type,clips:[]};layout.push(row)}
        row.last=end;
        const id=audioKey(file),len=DB.assets[id]?.duration||duration;
        const title=`${name} · ${range(start,end)}`;
        row.clips.push(btn(miss?"未入混":wave(id,offset/len,(offset+end-start)/len,192*(end-start)/duration),
          act,arg,"clip"+(miss?" dash":""),`style="left:${start*100/duration}%;width:${100*(end-start)/duration}%" data-start="${start}" data-end="${end}" title="${esc(title)}" aria-label="${esc(title)}"`));
    }
    if(m)push("master",0,duration,m,"最终混音","master",0);
    c.wins.forEach((w,i)=>{
        const spans=w.accepted?.length&&m?w.accepted:[{start:w.start,end:w.end}];
        if(!w.accepted?.length&&m)return;
        spans.forEach(s=>push("v2a",s.start,s.end,w.wav,s.id||"视频首轮","window",i,s.start-w.start));
    });
    const extra=c.mix.filter(s=>s.id).map(s=>({...s}));
    for(const e of c.unresolved)extra.push({...e,missing:true});
    for(const kind of ["sound_effect","speech","music","song"]){
        extra.filter(e=>e.audio_type===kind).sort((a,b)=>a.start_time-b.start_time).forEach(e=>{
            const actual=DB.assets[audioKey(e.wav_file)]?.duration??duration;
            push(kind,e.start_time,Math.min(e.end_time,e.start_time+actual),e.wav_file,e.id,"event",e.id,0,e.missing);
        });
    }
    const ticks=Array.from({length:6},(_,i)=>`<span>${short(i*duration/5)}s</span>`).join("");
    const tracks=layout.map((r,i)=>`<div class="track" style="--color:${colors[r.type]}"><span class="name" style="color:var(--color)">${types[r.type]}${i&&layout[i-1].type===r.type?" "+(layout.slice(0,i).filter(t=>t.type===r.type).length+1):""}</span><div class="lane">${r.clips.join("")}</div></div>`).join("");
    $("timeline").innerHTML=`<div class="timelineTop"><h2>${m?"混音时间线":"首轮生成时间线"}</h2><div class="spacer"></div><span class="mono"><span id="clock">00:00.00</span> / ${clock(duration)}</span>${btn(icon("rewind"),"zero","","square",'aria-label="回到开头" title="回到开头"')}</div><div class="tl"><div class="scale" title="点击定位">${ticks}</div>${tracks}<div id="needle"><i></i></div></div><div id="hint">${m?"点击波形查看对应记录，点击刻度跳转播放位置。":"前段没有生成窗口。未生成成片，仅展示首轮录音。"}</div>`;
    const hint=$("hint").textContent;
    $("timeline").querySelectorAll(".clip").forEach(el=>{
        el.onmouseenter=()=>$("hint").textContent=el.title;
        el.onmouseleave=()=>$("hint").textContent=hint;
    });
    updateTime();
}
function updateTime(){
    if(!$("clock"))return;
    const t=Math.min(c.row.duration,video.currentTime||0);
    $("clock").textContent=clock(t);
    $("needle").firstChild.style.left=t*100/c.row.duration+"%";
    if(limit!==null&&t>=limit){video.pause();limit=null}
}
function videoTick(){updateTime();if(!video.paused)requestAnimationFrame(videoTick)}
video.onplay=()=>{stopPlayers(video);$("play").hidden=true;videoTick()};
video.onpause=()=>{$("play").hidden=false};
video.ontimeupdate=video.onseeked=updateTime;
video.onvolumechange=()=>{volume=video.volume;if(mode==="input"&&!video.muted)video.muted=true};
video.onerror=()=>{$("mediaError").hidden=false;$("mediaError").textContent="浏览器无法解码预览视频。可下载成片或在下方试听 WAV。";$("play").hidden=true};
$("play").innerHTML=icon("play");


function segment(a,b,track="final",caption="听片段"){
    return btn(icon("play")+esc(caption),"range",`${a}|${b}|${track}`,"inline");
}
function stagePlan(){
    const ev=c.initial;
    const description=table(["事件 ID","声源","时间区间","增益","首轮处理",""],ev.map(e=>{
        const clips=c.wins.flatMap(w=>w.accepted||[]).filter(s=>s.id===e.id);
        const pending=c.pending.filter(p=>p.id===e.id||p.id.startsWith(e.id+"_part"));
        const label1=e.audio_type!=="sound_effect"?"单独生成":!clips.length?"全部待补":pending.length?"部分覆盖":"全部覆盖";
        return [btn(esc(e.id),"planDetail",e.id,"tablelink"),`${eventLabel(e.id)} <small> · ${types[e.audio_type]}</small>`,`<span class="mono">${range(e.start_time,e.end_time)}</span>`,`${e.volume_db} dB`,
            tag(label1,clips.length?"complete":"accent"), btn("查看 "+icon("next"),"planDetail",e.id,"inline")];
    }));
    const auto=c.row.auto_plan;
    const steps=c.planning?.steps||[];
    const planning=auto?raw("任务指令",c.row.brief)+steps.map((r,i)=>raw((i?"规划监督":"场景规划")+" · "+(r.model||"LLM"),r)).join(""):"";
    return head("事件计划",auto?"画面规划与监督":"固定 JSONL · 跳过自动规划",btn(icon("json")+" 输入 / 输出","stageRaw",0,"btn"))+
      `<p class="note">输入为 ${esc(c.row.video.split("/").pop())} 无声画面与${auto?"任务指令":esc(c.row.plan.split("/").pop())}。校验并统一字段后，系统按类型分发 ${ev.length} 个事件，优先处理视频音效。</p><div class="block">${description}</div>`+
      planning+raw((auto?"规划结果 · ":"输入 · ")+c.row.plan,c.plan)+raw("输出 · stage1_output.json",c.s1)+raw("输出 · original.jsonl",c.initial);
}
function planDetail(id){
    const e=c.initial.find(z=>z.id===id),p=c.pending.filter(z=>z.id===id||z.id.startsWith(id+"_part"));
    const spans=c.wins.flatMap((w,i)=>(w.accepted||[]).filter(s=>s.id===id).map(s=>({...s,i})));
    modal(`${id} · ${label(id)}`,`<p class="data">${esc(e.description)}</p>${e.text?line("台词",e.text)+line("表演指令",e.instruction):""}
    ${line("计划区间",range(e.start_time,e.end_time))}${line("初始增益",e.volume_db+" dB")}
    <div class="box block"><h3>首轮采纳</h3>${spans.map(s=>btn(`${range(s.start,s.end)} ${icon("next")}`,"window",s.i,"btn")).join(" ")||"无"}</div>
    <div class="box"><h3>待补片段</h3>${p.map(s=>`<div class="line"><code>${esc(s.id)}</code>${range(s.start_time,s.end_time)}${results(c)[s.id]?btn("查看候选 "+icon("next"),"event",s.id,"inline"):"未进入生成"}</div>`).join("")||"全部由首轮覆盖"}</div>${raw("原始输入",c.plan.find(z=>z.id===id)||e)}${raw("标准化事件",e)}`);
}
function reviewLog(reviews){
    return (reviews||[]).map((r,i)=>{
        const q=r.question||"";
        const kind=r.opening_pass?"起始段复听":r.window_interval?"局部复核":q.startsWith("Transcribe")?"盲转写":q.startsWith("Listen without")?"独立盲听":q.startsWith("Listen again")?"对照计划复听":"录音评审";
        const clip=r.window_interval?audio(r.wav,kind+" · 窗口内 "+range(...r.window_interval)):r.opening_pass?audio(r.wav,kind):"";
        return `<details><summary>请求 ${pad(i+1)}　${kind}${r.error?" · 格式或服务异常":""}　·　${esc(r.reviewer||"listener")}</summary><div class="label">输入 WAV</div><p class="mono">${esc(r.wav)}</p>${clip}<div class="label block">输入指令</div><pre>${js(q)}</pre><div class="label block">原始响应</div><pre>${js(r.answer||"无响应")}</pre>${r.error?`<p class="bad">${esc(r.error)}</p>`:""}</details>`;
    }).join("");
}
function openingReview(w){
    const check=w.opening_check;
    if(!check)return "";
    const trends={rising:"渐强",falling:"渐弱",steady:"稳定",uncertain:"不确定"};
    const [a,b]=check.window_interval||[];
    const excerpt=(w.reviews||[]).find(r=>r.opening_pass&&audioKey(r.wav));
    return `<div class="box block"><div class="line"><h3>起始段复听 · ${esc(check.id)}</h3>${check.accepted?tag("已采纳","good"):tag("未采纳","warn")}</div>
        ${b>a?line("窗口内复听区间",range(a,b))+segment(w.start+a,w.start+b,"first","对照首轮音画"):""}
        ${Number.isFinite(check.level_change_db)?line("实测首尾电平变化",fmt(check.level_change_db,1)+" dB"):""}
        ${check.level_change?line("Omni 盲听趋势",trends[check.level_change]||check.level_change):""}
        ${check.reason||check.error?line("未采纳原因",check.reason||check.error):""}
        ${excerpt?audio(excerpt.wav,"起始段盲听输入"):""}
        ${raw("起始段复听记录",check)}</div>`;
}
function stageV2a(){
    const w=c.wins[win];if(!w)return empty("未生成视频音效窗口");
    const found=w.observations||[], spans=w.accepted||[], rejected=Object.entries(w.rejected||{});
    const match=spans.map(s=>{
        const what=found.find(o=>o.index===s.index)?.sound||"缺少记录";
        const same=c.initial.find(x=>x.id===s.id)?.description===s.evidence;
        return [btn(esc(s.id),"planDetail",s.id,"tablelink"),`<span class="${placeholder(what)?"warn":""}">${esc(what)}</span>`,range(s.start,s.end),`${fmt(s.quality)} / ${fmt(s.confidence)}`,`${s.local_review==="opening"?tag("起始段复听"):""} ${same?tag("照录计划","warn"):""} ${placeholder(what)?tag("模板词","warn"):""} ${segment(s.start,s.end,"first")}`];
    });
    const inWin=c.initial.filter(e=>e.audio_type==="sound_effect"&&e.start_time<w.end&&e.end_time>w.start);
    const view=found.map(s=>[s.index,range(s.start,s.end),`${s.opening_pass?tag("起始段复听"):""} <span class="${placeholder(s.sound)?"warn":""}">${esc(s.sound)}</span>`,segment(s.start+w.start,s.end+w.start,"first","定位试听")]);
    const blinded=found.filter(s=>placeholder(s.sound)).length;
    return head("视频首轮与覆盖判定","MMAudio → "+esc(w.reviews?.[0]?.model_name||"Omni"),btn(icon("json")+" 输入 / 输出","stageRaw",1))+
    tabs(c.wins.map((z,i)=>`窗口 ${i+1}　${range(z.start,z.end)}`),"win",win)+
    `<div class="cols block"><div class="box"><h3>输入 · 视频窗口</h3>${line("全片时间",range(w.start,w.end))}${line("目标音效",inWin.map(e=>e.id).join("、")||"无")}${line("生成方式","MMAudio 视频条件，正向提示为空")}<div class="tools">${segment(w.start,w.end,"input","播放原片")}${segment(w.start,w.end,"first","播放首轮音画")}</div>
    ${raw("窗口涉及的计划事件",inWin)}</div>
    <div class="box"><h3>输出 · 首轮录音</h3><p>${found.length} 条盲听标签，${spans.length} 段获采纳。${blinded?`<span class="warn">${blinded} 条标签照抄示例。</span>`:""}</p>
    ${audio(w.wav,"MMAudio · 未经掩码的完整窗口")}</div></div>
    ${openingReview(w)}
    <div class="block">${head("采纳证据","采用全片时间，质量和置信度来自当次回复")}${match.length?table(["计划事件","盲听标签","采纳区间","质量 / 置信度","核查"],match):"<p class='note'>本窗口未采纳任何区间。</p>"}</div>
    ${w.error?`<p class="bad">${esc(w.error)}</p>`:""}
    ${(w.warnings||[]).map(message=>`<p class="warn">${esc(message)}</p>`).join("")}
    <details><summary>全部盲听标签 · ${view.length} 条（窗口内时间）</summary>${table(["编号","局部时间","盲听内容",""],view)}</details>
    ${raw("采纳详情 · 含证据原文与实际增益",spans)}
    ${w.boundary_check?raw("越界交集复听 · 申报只供核查，实际采纳以采纳详情为准",w.boundary_check):""}
    <details><summary>未采纳及原因 · ${rejected.length} 条</summary>${table(["事件","理由"],rejected.map(([id,msg])=>[esc(id),esc(msg)]))}</details>
    <details><summary>Omni 输入与原始回答 · ${(w.reviews||[]).length} 次调用</summary>${reviewLog(w.reviews)}</details>
    <hr>${head("音效扣除后的待补计划",c.initial.length+" 个原事件 → "+c.pending.length+" 个待办片段")}
    <p class="note">按原事件 ID 扣除确认区间，同一事件的多段残留会拆成多个片段。人声和音乐保留给各自的专家。</p>
    <div class="block">${table(["待补 ID","类别","全片时间","下一步"],c.pending.map(e=>[esc(e.id),types[e.audio_type],range(e.start_time,e.end_time),results(c)[e.id]?btn("查看生成 "+icon("next"),"event",e.id,"inline"):"尚未生成"]))}</div>${raw("交接输出 · pending.jsonl",c.pending)}`;
}
function empty(title){
    return `<div class="empty"><h2>${esc(title)}</h2><p class="note block">${esc(c.notes[0]?.[1]||"该阶段没有可用记录。")}</p>${c.row.error?raw("查看错误堆栈",c.row.error):""}<div class="tools block">${btn("回到视频首轮","stage",1)}${btn("查看待补计划","stageRaw",1)}</div></div>`;
}


const roleName=role=>role==="mix supervisor"?"混音监督":role==="level adjustment"?"轨道增益":role.startsWith("Specialize")?"输入细化":role.startsWith("As the same")?"专家自审":role.startsWith("As supervisor")?"监督复核":role;
function stageExperts(){
    if(!c.trace.length)return empty("第二阶段没有落盘的专家回复");
    const r=c.trace[step],replay=c.replay[step], before=r.request?.data?.events||replay?.before||[],after=r.applied||replay?.after||[];
    const name=types[r.kind]||"全局", items=c.trace.map((x,i)=>btn(`<small class="mono">${pad(i+1)}</small><div>${types[x.kind]||"全局"} · ${esc(roleName(x.role))}</div>`,"step",i,"stepItem "+(i===step?"sel":""))).join("");
    const updates=r.response?.updates||[];
    const changes=after.map(e=>{
        const old=before.find(z=>z.id===e.id)||{};
        const tool=e.model_candidates?.[0],args=e.refined_inputs?.[tool]||{};
        const revised=JSON.stringify(old.refined_inputs)!==JSON.stringify(e.refined_inputs);
        return [esc(e.id),esc(tool),`${old.volume_db??"—"} → ${e.volume_db} dB`,esc(args.text?args.text+" · "+(args.instruction||""):args.prompt),revised?tag("输入更新"):old.volume_db!==e.volume_db?tag("增益更新","good"):"<small>沿用</small>"];
    });
    return head("专家协作",`${esc(r.model||"Qwen3.5-9B")} · ${c.trace.length} 轮`,btn(icon("json")+" 输入 / 输出","stageRaw",2))+
    `<div class="stack"><div class="rail">${items}</div><div class="content"><div class="line"><h3>${pad(step+1)}　${name} · ${esc(roleName(r.role))}</h3>${tag(r.request?"原始记录":"回放推导",r.request?"good":"accent")}</div>
    <p class="note block">${r.request?"本步骤包含原始请求和实际生效的内容。":replay?"运行时只保存了角色和回复。下方按当时的合并规则还原各轮输入与生效事件，最终结果已与 stage2_output.json 核对一致。":"当时未保存各轮完整输入，仅展示可核对的阶段输入和原始回复。"}</p>
    <div class="box block"><h3>输入</h3><p>${esc(r.role)}</p><p class="note">${before.length?before.map(e=>esc(e.id)).join(" · "):"参见下方阶段输入"}</p>
    ${raw(r.request?"本轮原始请求":"输入事件 · "+(replay?"推导":"阶段起点"),r.request||replay?.before||c.pending)}</div>
    <div class="box"><h3>专家回复${updates.length?" · "+updates.length+" 条建议":""}</h3>
    ${r.error?`<p class="bad">${esc(r.error)}</p>`:""}
    ${updates.length?table(["ID","原始建议"],updates.map(u=>[esc(u.id),`<span class="data">${js(u.inputs??u.refined_inputs??u.volume_db??u)}</span>`])):`<pre>${js(r.response||r.error)}</pre>`}
    ${raw("完整回复",r.response||r.error)}${r.attempts?raw("各次尝试",r.attempts):""}</div>
    ${changes.length?`<div class="block"><h3>实际生效 · ${changes.length} 个事件</h3><div class="block">${table(["ID","工具","增益","输入","结果"],changes)}</div>${raw("应用后事件",after)}</div>`:""}
    ${raw("阶段最终输出 · stage2_output.json",c.s2)}</div></div>`;
}
const issues={weak_foreground:"前景音效偏弱",late_onset:"起音偏晚",near_silence:"近静音",script_mismatch:"台词不一致",spoken_instruction:"疑似读出指令",quality:"质量不足",alignment:"对齐不足",aesthetics:"美感不足",reviewer_retry:"要求重试",reviewer_repair:"要求修复",clipping_risk:"削波风险",unconfirmed_texture:"持续环境声未获确认",unverified_layer:"分轨复听未通过",unconfirmed_music:"配乐要素复核未通过",unconfirmed_fade:"尾段淡出未获确认",short_gap_underfill:"补音未覆盖整个短缺口"};
Object.assign(issues,{missing_pass_decay:"经过后未渐弱",texture_level_jump:"音效拼接处持续变响",flat_motion:"缺少计划中的渐强或渐弱"});
function actionLabel(n){
    if(n.action==="motion"&&n.args?.direction==="pass")return "经过时的响度修复";
    if(n.action==="layers")return "分层合成";
    if(n.action==="motion")return n.args?.direction==="rise"?"渐强修复":n.args?.direction==="fall"?"渐弱修复":"动态修复";
    return n.type==="generation"?"生成":n.action==="sustain"?"环境声延展":esc(n.action);
}
function motionReview(n){
    if(n.action!=="motion")return "";
    const a=n.args||{};
    const delta=[a.before_delta_db,a.after_delta_db];
    return `<h3>${actionLabel(n)}</h3>
        ${Number.isFinite(a.apex)?line("计划最接近时刻",fmt(a.apex,2)+" s（片段内）"):""}
        ${delta.every(Number.isFinite)?line("首尾电平差",delta.map(x=>fmt(x,1)+" dB").join(" → ")):""}
        ${audio(a.input,"动态修复前")}`;
}
function layerVerdict(check){
    if(!check)return "";
    const first=check.evaluation, second=check.quality_check;
    if(check.error||!first)return raw("分轨复听未完成",check);
    const passed=check.accepted??(first.issues?.length===0);
    return line("分轨复听",passed?"通过":"未通过")+
        (first.scores?line("初评建议",first.action)+scores(first.scores):"")+
        (first.issues?.length?line("初评问题",first.issues.map(k=>issues[k]||k).join("、")):"")+
        (first.observations?line("初评听到的内容",first.observations):"")+
        (second?line("独立复核原因",second.criterion==="aesthetics"?"美感单项临界":"质量单项临界")+
            line("人群分轨独立复核",second.error?"未完成":second.resolved?"通过":"未通过")+
            (Number.isFinite(second.confidence)?line("复核置信度",fmt(second.confidence)):"")+
            (typeof second.group_voices==="boolean"?line("确认多人交谈",second.group_voices?"是":"否"):"")+
            (typeof second.clean==="boolean"?line("录音无干扰",second.clean?"是":"否"):"")+
            (second.scores?scores(second.scores):"")+
            (second.observations?`<p class="data">${esc(second.observations)}</p>`:""):"")+
        raw("分轨复听原始记录",check);
}
function layerAttempts(plan){
    if(!Array.isArray(plan.attempts)||!plan.attempts.length)return "";
    const entries=plan.attempts.map((a,i)=>{
        const used=a.usage?.completion_tokens;
        const count=used==null?"—":String(used)+(a.max_tokens?" / "+a.max_tokens:"");
        const format=a.json_object==null?"—":a.json_object?"JSON 对象":"提示词";
        const outcome=a.finish_reason==="length"?"达到输出上限":a.error||"成功";
        return [String(i+1),format,esc(count),esc(outcome)];
    });
    return line("分轨规划",(plan.model||"规划模型")+" · 请求 "+plan.requested+" 轨")+
        table(["尝试","格式控制","输出 token","请求结果"],entries)+
        raw("逐次请求与原始返回",plan.attempts);
}
function layerReview(n){
    if(n.action!=="layers"&&!n.layer_plan)return "";
    const plan=n.layer_plan||{}, layers=Array.isArray(plan.layers)?plan.layers:[];
    const tracks=layers.map((entry,i)=>{
        const layer=entry||{}, title="子轨 "+(i+1)+(i?" · 细节声":" · 环境底声");
        const prompt=layer.args?.prompt;
        const revision=plan.group_voice_layer===i+1?plan.group_voice_revision:null;
        const check=n.evaluation?.layer_checks?.find(x=>x.index===i);
        return `<div class="box"><h3>${title}</h3>
            ${plan.reviewed_from?line("音频来源","沿用已有录音"):plan.reused_from?line("音频来源",layer.reused_from?"沿用原始分轨":"本轮重新生成"):""}
            ${revision?line("专家原提示",revision.original):""}
            ${revision?line("调整原因",revision.reason==="simultaneous_voices"?"明确多人同时交谈":"移除未要求的呼吸或音高提示"):""}
            ${prompt?`<p class="data">${esc(prompt)}</p>`:""}
            ${layer.highpass_hz?line("去除直流偏置",layer.highpass_hz+" Hz 高通"):""}
            ${Number.isFinite(layer.rms)&&layer.rms>0?line(layer.highpass_hz?"处理后 RMS":"原始 RMS",fmt(20*Math.log10(layer.rms),1)+" dBFS"):""}
            ${Number.isFinite(layer.listener_rms)&&layer.listener_rms>0?line("16 kHz 单声道 RMS",fmt(20*Math.log10(layer.listener_rms),1)+" dBFS"):""}
            ${layer.verify_source?line("单轨复核原因","人群交谈"):""}
            ${layer.band_correction_db?line("合成增益中的额外衰减",fmt(layer.band_correction_db,1)+" dB"):""}
            ${Number.isFinite(layer.gain_db)?line("合成增益",fmt(layer.gain_db,1)+" dB"):""}
            ${audio(layer.wav,title+" · 增益调整前")}
            ${layerVerdict(check)}
            ${layer.args?raw("MMAudio 请求参数",layer.args):""}</div>`;
    }).join("");
    return `<div class="block"><h3>音效专家 · 分层方案</h3>
        ${plan.reviewed_from?line("本轮仅复核人群声，沿用录音和初评",plan.reviewed_from):""}
        ${plan.reused_from?line("沿用已有分层方案",plan.reused_from):""}
        ${layerAttempts(plan)}
        ${plan.error?`<p class="bad">${plan.error==="Ambience plan unavailable"?"未取得可用的分轨方案，改为整轨生成。":esc(plan.error)}</p>`:""}
        ${plan.applied||n.action==="layers"?`<p class="note">各子轨合成后由 Omni 复听完整候选。</p><div class="cols block">${tracks}</div>`:'<p class="note">本次未采用分层方案。</p>'}
        ${plan.request?raw("分层请求原文",plan.request):""}
        ${plan.response?raw("音效专家原始回复",plan.response):""}
        ${plan.self_review?raw("空分层方案复核",plan.self_review):""}
        ${raw("分层记录与合成参数",plan)}</div>`;
}
function scores(s){
    return `<div class="scorebar">${Object.entries({quality:"质量",alignment:"对齐",aesthetics:"美感"}).map(([k,l])=>`<div style="--c:${s[k]>=.7?"#78dbbc":"#ff987f"};--pct:${s[k]*100}%">${l}<b>${fmt(s[k])}</b><i></i></div>`).join("")}</div>`;
}
function stageCandidates(){
    const all=results(c),t=all[selected];
    if(!t)return empty(c.asset.final?"没有需要单独生成的事件":"未进入生成评审");
    const rail=Object.entries(all).map(([k,r])=>btn(`<div>${eventLabel(k)}<small>${esc(k)} · ${r.nodes.length-1} 条</small></div><i class="dot ${r.accepted?"good":"warn"}"></i>`,"pick",k,"pick "+(selected===k?"sel":""))).join("");
    const e=t.nodes[0].event,n=t.nodes[node],f=n.fit||{},r=n.evaluation;
    const choices=t.nodes.slice(1).map((z,i)=>`#${i+1} ${actionLabel(z)} ${z.accepted?"✓":z.error?"!":"×"}`);
    const admitted=t.node===node&&c.mix.some(s=>s.id===selected&&s.wav_file===n.wav);
    const status=admitted?(t.fallback?tag("保留候选 · 待复核","warn"):tag("已入混","good")):t.node===node?tag("记录候选 · 未入混","warn"):tag("未采纳","warn");
    return head("逐事件生成与复听",`${Object.keys(all).length} 个事件 · ${takes(c)} 条候选`,btn(icon("json")+" 输入 / 输出","stageRaw",3))+
    `<div class="stack"><div class="rail">${rail}</div><div class="content">
      <div class="line"><h3>${eventLabel(selected)}　<code>${esc(selected)}</code></h3><span class="mono">${range(e.start_time,e.end_time)} · ${e.volume_db} dB</span></div>
      <p class="data block">${esc(e.description)}</p>
      <div class="line block">${tabs(choices,"node",node-1)}${status}</div>
      <div class="cols block">
      <div class="box"><h3>${esc(n.model)} · ${c.s3.group_voice_recheck?"沿用已有录音":n.parent?`由 #${n.parent} 修复`:"从计划生成"}</h3>
      ${c.s3.worker_models?.[n.model]?line("权重版本",c.s3.worker_models[n.model]):""}
      ${n.action==="motion"?motionReview(n):Object.entries(n.args||{}).map(([k,v])=>line(k,typeof v==="object"?JSON.stringify(v):v)).join("")}
      ${n.retry_prompt?.source==="short_direction"?'<p class="note">根据上一条复听结果精简合成指令，保留角色和台词，仍按完整要求复听。</p>':""}
      ${n.expert_revision?raw(n.expert_revision.applied?(e.audio_type==="music"?"配乐专家重写提示":"音效专家重写提示"):"专家改写未采用",n.expert_revision):""}
      ${n.retry_prompt?.reason==="contradicts_music_goal"?'<p class="warn">改写建议删去了计划指定的配乐要素，未采用该建议。</p>':""}
      ${n.action==="sustain"?'<p class="note">从首窗提取声音，交叉淡化延展到计划时长，再由 Omni 复听完整修复结果。</p>':""}
      ${f.fit==="attack_crop"?'<p class="note">两个片段能量接近，优先保留开头的起音和自然衰减。</p>':""}
      ${f.fit&&f.fit!=="original"?line("时长适配",`${fmt(f.source_duration,3)} s → ${fmt(f.duration,3)} s · `+(f.fit==="tempo"?`保调变速 ${fmt(f.tempo)}×`:`截取起点 ${fmt(f.offset,3)} s`)):""}
      ${n.wav?audio(n.wav,n.action==="layers"?"合成后送审音频":n.action==="motion"?"动态修复后送审音频":"送审音频"):""}
      ${f.source_wav&&f.source_wav!==n.wav?audio(f.source_wav,"适配前的生成结果"):""}
      ${admitted?`<div class="block">${segment(e.start_time,e.end_time,"final","对照成片中的这一段")}</div>`:""}</div>
      <div class="box"><h3>${esc(n.reviews?.[0]?.model_name||"Omni")} · 直接评审</h3>
      ${n.error?`<p class="bad">${esc(n.error)}</p>`:""}
      ${r?scores(r.scores)+`<p class="note">每项门槛 0.70 · 模型建议 ${esc(r.action)}</p>
      ${(r.issues||[]).map(k=>tag(issues[k]||k,"warn")).join(" ")}
      ${Number.isFinite(n.timing_check?.level_step_db)?line("拼接处响度变化",fmt(n.timing_check.level_step_db,1)+" dB"):""}
      ${Number.isFinite(n.timing_check?.edge_change_db)?line("首尾电平差",fmt(n.timing_check.edge_change_db,1)+" dB"):""}
      ${Number.isFinite(n.timing_check?.tail_over_apex_db)?line("尾段相对经过时的响度",fmt(n.timing_check.tail_over_apex_db,1)+" dB"):""}
      ${r.issues?.includes("short_gap_underfill")&&Number.isFinite(f.duration)?line("补音时长 / 缺口",fmt(f.duration,3)+" s / "+fmt(e.end_time-e.start_time,3)+" s"):""}
      ${r.transcript!==undefined?line("盲转写",r.transcript)+line("原台词",e.text||n.args?.text):""}
      ${line("听到的内容",r.observations)}${line("评审意见",r.feedback)}
      ${r.parts?.[0]?.music_check?raw(r.parts[0].music_check.present?"配乐要素复核通过":"配乐要素未获确认",r.parts[0].music_check):""}
      ${r.fade_check?line("尾段渐弱复核",r.fade_check.resolved?"已确认淡出":"未确认淡出")+
        (Array.isArray(r.fade_check.levels_dbfs)?line("最后 3 秒 · 每 0.5 秒 RMS",r.fade_check.levels_dbfs.join(" → ")+" dBFS"):"")+
        audio(r.fade_check.wav,"尾段独立复听")+raw("尾段证据与电平变化",r.fade_check):""}
      ${r.signal?.peak_dbfs!=null?line("候选峰值",fmt(r.signal.peak_dbfs,1)+" dBFS")+line("开头静音",fmt(r.signal.leading_silence,3)+" s"):""}
      ${r.signal?.max_10ms_rms_dbfs!=null?line("最响 10 ms 的 RMS",fmt(r.signal.max_10ms_rms_dbfs,1)+" dBFS"):""}
      ${n.action==="sustain"?line("持续环境声确认",r.parts?.[0]?.continuous_texture===true?"已确认":"未确认"):""}
      ${r.revised_prompt?line("改写建议",r.revised_prompt):""}
      ${n.delivery_check?raw("台词与表演复核",n.delivery_check):""}
      ${n.stem_check?raw("单轨独立复核",n.stem_check):""}
      ${n.delivery_check?.error||n.stem_check?.error?line("复核未完成",n.delivery_check?.error||n.stem_check.error):""}
      ${admitted&&t.fallback_reason==="verified_delivery"?'<p class="warn">台词逐字匹配，复核后作为表演备选入混，仍需试听。</p>':admitted&&t.fallback_reason==="verified_stem"?'<p class="warn">初审建议重试，独立复核通过后作为备选入混。</p>':""}
`:"<p>没有可用评分</p>"}</div></div>
      ${layerReview(n)}
      ${raw("生成输入与适配记录",{event:e,model:n.model,args:n.args,fit:f})}
      ${reviewLog(n.reviews)}
      ${raw("保存的候选树 · 含父节点、所有尝试和原始回复",t)}
      </div></div>`;
}
function stageMix(){
    if(!c.asset.master)return empty("本次未生成混音和视频");
    const info=DB.assets[c.asset.master];
    const mix=c.mix.flatMap(s=>{
        if(s.accepted)return s.accepted.map(a=>[btn(esc(a.id),"window",c.wins.findIndex(w=>w.wav===s.wav_file),"tablelink"),"首轮音效",range(a.start,a.end),a.volume_db+" dB",segment(a.start,a.end)]);
        return [[btn(esc(s.id),"event",s.id,"tablelink"),esc(results(c)[s.id]?.nodes?.[results(c)[s.id]?.node]?.model||types[s.audio_type]),range(s.start_time,s.end_time),s.volume_db+" dB",segment(s.start_time,s.end_time)]];
    });
    return head("最终混音",c.mix.length+" 份录音 · 共享窗口仅混入一次",btn(icon("json")+" 输入 / 输出","stageRaw",4))+
        `<div class="cols"><div class="box"><h3>输出 · ${sec(info.duration)} / ${info.rate/1000} kHz</h3>
        ${audio(c.asset.master,"原始双声道 WAV")}<div class="tools block">${btn(icon("down")+" MP4","download",c.asset.mp4)}${btn(icon("down")+" WAV","download",c.asset.master)}${segment(0,c.row.duration,"final","播放成片")}</div></div>
        <div class="box"><h3>文件核验</h3>${line("峰值",info.peak+" dBFS")}${line("均方根",info.rms+" dBFS")}</div></div>
        ${c.unresolved.map(e=>`<div class="callout block">${icon("alert")}<span>${esc(e.id)} 未通过，成片遗漏${types[e.audio_type]}。</span>${btn("查看候选","event",e.id,"more")}</div>`).join("")}
        <div class="block">${table(["混入事件","来源","时间区间","增益","成片"],mix)}</div>
        ${(c.supervision?.speech||[]).filter(s=>s.effect_duck).map(s=>raw("对白避让 · "+s.id+" / "+s.effect_duck.id,s.effect_duck)).join("")}
        ${(c.s3.fallback||[]).map(id=>`<div class="callout block">${icon("alert")}<span>${esc(id)} 达到重试上限，已混入待复核候选。</span>${btn("查看候选","event",id,"more")}</div>`).join("")}
        ${c.supervision?.after?`<div class="box block"><h3>混音监督</h3>${line("综合响度",c.supervision.before.lufs+" → "+c.supervision.after.lufs+" LUFS")}${line("真实峰值",c.supervision.after.true_peak_dbtp+" dBTP")}${raw("接缝、对白与总线处理",c.supervision)}</div>`:""}
        ${raw("实际混音输入 · stage3_mix_segments.json",c.mix)}${raw("未通过 · unresolved.jsonl",c.unresolved)}${raw("输出路径",c.s3.mixed)}
        `;
}


function renderStage(){
    $("steps").innerHTML=titles.map((s,i)=>btn(`<i>${pad(i+1)}</i>${s}`,"stage",i,`step ${i===stage?"sel":""} ${c.row.status==="failed"&&i===2?"err":""}`,`aria-pressed="${i===stage}"`)).join("");
    $("stage").innerHTML=[stagePlan,stageV2a,stageExperts,stageCandidates,stageMix][stage]();
    initAudio();
    const chosen=$("stage").querySelector(".rail .sel");
    if(chosen&&innerWidth<=800)chosen.parentElement.scrollLeft=chosen.offsetLeft-chosen.parentElement.offsetLeft;
    const tab=$("steps").children[stage];
    if(innerWidth<=800)$("steps").scrollLeft=tab.offsetLeft-$("steps").offsetLeft-25;
    try{ history.replaceState(null,"","#"+[c.key,stage,stage===3?selected:stage===2?step:win,node].join("/")); }catch{/* Local previewers sometimes disallow hash changes. */}
}
function go(next,jump=false){
    stage=next; renderStage();if(jump||$("steps").getBoundingClientRect().top<0)$("process").scrollIntoView({block:"start"});
}
function goEvent(key,scroll=true){
    if(!results(c)[key])return;
    selected=key;node=results(c)[key].node||1;
    go(3,scroll);
}
function modal(title,body){
    $("modalTitle").textContent=title;$("modalBody").innerHTML=body;
    if(!$("modal").open)$("modal").showModal();
    $("modal").scrollTop=0;
}
function diagnostic(){
    const total=rows.reduce((n,x)=>n+takes(x),0);
    const all=rows.map((x,i)=>[btn(esc(x.title),"case",i,"inline"),state(x.row.status),x.initial.length,x.wins.length,takes(x)||"—",x.supervision?.after?.lufs??"—",esc(x.notes[0]?.[0]||"—")]);
    modal("批次诊断",`${head(`${rows.length} 个案例 · ${total} 条生成候选`,"完成状态只代表执行结果")}
      ${table(["案例","流程","事件","视频窗","候选","LUFS","优先复核"],all)}
      ${rows.map((x,i)=>`<div class="box block"><div class="line"><h3>${esc(x.title)}　${state(x.row.status)}</h3>${btn("进入回放 "+icon("jump"),"case",i,"inline")}</div><p>${esc(x.row.error||"")}</p>
      ${x.notes.map(([label,desc],j)=>`<div class="block">${btn(esc(label)+" "+icon("next"),"diagnose",i+"|"+j,"inline")}<p class="note">${esc(desc)}</p></div>`).join("")}</div>`).join("")}`);
}
function locate(i){
    const [, ,s,v]=c.notes[i];
    if(s===3)goEvent(v);
    else if(s===4){video.currentTime=v;go(4);$("screen").scrollIntoView({block:"center"})}
    else{if(s===1)win=v;go(s,true)}
}
function stageRaw(i){
    const records=[
        {video:c.row.video,plan:c.plan,planning:c.planning,stage1_output:c.s1,original:c.initial},
        {video:c.row.video,original:c.initial,v2a:c.wins,video_segments:c.fixed,pending:c.pending},
        {pending:c.pending,video_segments:c.fixed,stage2_trace:c.trace,stage2_output:c.s2},
        {stage2_output:c.s2,results:results(c)},
        {stage3_mix_segments:c.mix,mix_trace:c.supervision,unresolved:c.unresolved,fallback:c.s3.fallback,mixed:c.s3.mixed}
    ][i];
    if(i>=2&&c.row.error)records.error=c.row.error;
    modal(titles[i]+" · 输入与输出",`<pre>${js(records)}</pre>`);
}
function source(){
    modal("运行记录 · "+c.key,`<div class="line"><span class="mono">${esc(c.batch)}</span>${btn(icon("down")+" 导出 JSON","export")}</div>
    ${line("输入视频",c.row.video)}${line("事件计划",c.row.plan)}${line("运行目录",c.row.outdir)}
    ${c.asset.master?line("最终视频",c.row.mixed.video)+line("最终音频",c.row.mixed.audio):""}
    ${c.row.error?`<pre>${js(c.row.error)}</pre>`:""}
    <div class="tools block">${titles.map((t,i)=>btn(esc(t),"stageRaw",i)).join("")}</div>
    ${raw("运行记录",c.row)}`);
}
document.addEventListener("click",ev=>{
    const el=ev.target.closest("[data-a]");
    if(!el){
        const el2=ev.target.closest(".scale,.lane");
        if(el2){let box=el2.getBoundingClientRect();limit=null;video.currentTime=(ev.clientX-box.left)/box.width*c.row.duration}
        if(ev.target===$("modal"))$("modal").close();
        return;
    }
    const a=el.dataset.a,v=el.dataset.v,i=Number(v);
    const parts=(v||"").split("|");
    if($("modal").open&&!["export","stageRaw"].includes(a))$("modal").close();
    if(el.classList.contains("clip")){
        limit=null;
        const bounds=el.getBoundingClientRect();
        const fraction=ev.detail?Math.min(1,Math.max(0,(ev.clientX-bounds.left)/bounds.width)):0;
        video.currentTime=Number(el.dataset.start)+fraction*(Number(el.dataset.end)-Number(el.dataset.start));
    }
    switch(a){
        case "close":break;
        case "case":selectCase(i);break;
        case "mode":changeMode(v);break;
        case "play":video.paused?playMedia(video):video.pause();break;
        case "zero":video.currentTime=0;limit=null;break;
        case "window":win=i;go(1,true);break;
        case "event":goEvent(v);break;
        case "master":go(4,true);break;
        case "pick":goEvent(v,false);break;
        case "node":node=i+1;renderStage();break;
        case "stage":go(i);break;
        case "win":win=i;renderStage();break;
        case "step":step=i;renderStage();break;
        case "audit":diagnostic();break;
        case "locate":locate(i);break;
        case "diagnose":selectCase(+parts[0]);locate(+parts[1]);break;
        case "source":source();break;
        case "planDetail":planDetail(v);break;
        case "stageRaw":stageRaw(i);break;
        case "range":
            $("screen").scrollIntoView({block:"center"});playPosition(+parts[0],+parts[1],parts[2]);break;
        case "download":download(mediaURL(v),c.key+"_"+DB.assets[v].name);break;
        case "export":{
            const {asset,...detail}=c;
            const url=URL.createObjectURL(new Blob([JSON.stringify(detail,null,2)],{type:"application/json"}));
            download(url,c.key+"_trace.json");setTimeout(()=>URL.revokeObjectURL(url),5000);break;
        }
    }
});
function boot(){
    const [slug,st,entry,n]=location.hash.slice(1).split("/");
    const i=Math.max(0,rows.findIndex(z=>z.key===slug));
    $("app").hidden=false;$("loading").hidden=true;
    selectCase(i);
    if(!titles[st])return;
    stage=+st;
    if(stage===3&&Object.hasOwn(results(c),entry)){
        selected=entry;node=+n>0&&results(c)[entry].nodes[n]?+n:1;
    }else if(stage===1&&c.wins[entry])win=+entry;
    else if(stage===2&&c.trace[entry])step=+entry;
    renderStage();
}
boot();
