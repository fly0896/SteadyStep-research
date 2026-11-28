"use strict";
const screen = document.querySelector("#screen");
const questions = [
  ["How do you feel right now?", "Think about any new or concerning symptoms today.", ["I feel as usual", "I have a concerning symptom", "I’m not sure"]],
  ["Have you recently fallen?", "Include falls at home or outdoors.", ["No recent fall", "Yes, I fell recently", "I’m not sure"]],
  ["Would extra walking support help?", "Think about your usual mobility, indoors or outside.", ["No extra support", "Yes, extra support would help", "I’m not sure"]],
  ["Is there a local weather or air alert?", "Use the latest local notice, rather than the usual climate.", ["No known alert", "Yes, there is an alert", "I haven’t checked"]]
];
const cards = {
  falls:{label:"Fall prevention", source:"CDC · STEADI", body:"Ask a qualified health professional about fall prevention and which balance and strength activities fit your abilities. CDC has a home checklist and guides for older adults and caregivers.", url:"https://www.cdc.gov/steadi/patient-resources/index.html"},
  activity:{label:"Activity and balance", source:"World Health Organization · Physical activity", body:"Physical activity guidance for older adults includes aerobic activity, muscle strengthening, and balance. The right starting point depends on your abilities and health.", url:"https://www.who.int/publications/i/item/9789240015128"},
  weather:{label:"Local conditions", source:"WHO · Heat and health", body:"Pay attention to official local conditions and advice before outdoor activity. A past climate pattern does not tell you what conditions are like today.", url:"https://www.who.int/news-room/fact-sheets/detail/climate-change-heat-and-health"}
};
const outcomes = {
  pause:["Pause and get help if needed","This check cannot assess new symptoms. If symptoms are severe or you think this may be an emergency, contact local emergency services.",null],
  unsure:["Check with someone first","An answer about symptoms or falls is unclear. If you have a concern, ask a qualified health professional before changing your activity.",null],
  falls:["Bring up your recent fall","Ask a qualified health professional about a fall assessment and support options.", "falls"],
  weather:["Check the local alert","Review the current advice from local authorities before making an outdoor plan.", "weather"],
  support:["Plan around your support needs","Explore fall-prevention resources and ask about activities that fit your mobility.", "falls"],
  activity:["Explore activity guidance","Use the guide to plan a conversation about activity that suits you. This check does not clear you for exercise.", "activity"]
};
const state = {step:0, answers:[], outcome:null, topic:"falls", capacity:20, demo:false, audio:null};
let data = [];
fetch("/research.json").then(r=>r.json()).then(x=>{data=x;if(location.hash==="#study")render(false);}).catch(()=>{});
const btn = (txt,act,kind="") => `<button type="button" class="btn ${kind}" data-act="${act}">${txt}</button>`;
const disclaimer = '<p class="bottom-note">General education only · No fall-risk prediction or medical clearance</p>';
function home(){
  return `<section class="hero"><div class="hero-copy"><div class="eyebrow">BUILT AROUND OLDER ADULTS</div><h1>Better steps<br>start here.</h1><p>Check in before activity. Explore practical fall-prevention resources at your own pace.</p><div class="actions">${btn("Start check-in","begin")}</div></div><img src="/hero.svg" alt="Illustrated path across coastal hills under a coral sun"></section>
  <div class="grid">
  <section class="panel mist"><div class="kicker">01 · CHECK IN</div><h2>One question at a time.</h2><p>Review how you feel, recent falls, and local conditions.</p></section>
  <section class="panel tint"><div class="kicker">02 · EXPLORE</div><h2>See the source.</h2><p>Read or listen to a short evidence card with its original link.</p></section>
  <section class="panel peach"><div class="kicker">03 · STUDY</div><h2>See who is reached.</h2><p>Explore how a limited number of assessments changes coverage in the study cohort.</p></section>
  </div>${disclaimer}`;
}
function check(){
  const idx=state.step, [title,desc,options]=questions[idx];
  return `<div class="narrow"><div class="small-header"><div class="eyebrow">ACTIVITY CHECK-IN</div><h1>Before you move.</h1>${state.demo?'<p class="banner">Sample: Margaret, 72. She recently fell and is planning a walk.</p>':""}</div>
  <section class="panel"><div class="kicker">QUESTION ${idx+1} OF 4</div><div class="progress" role="progressbar" aria-label="Check-in progress" aria-valuenow="${idx+1}" aria-valuemax="4"><span style="width:${(idx+1)*25}%"></span></div>
  <h2>${title}</h2><p>${desc}</p><div class="choices">${options.map((s,i)=>`<button type="button" class="choice" data-act="answer" data-option="${i}" aria-pressed="${state.answers[idx]===i}">${s}</button>`).join("")}</div>
  ${btn(idx?"Previous question":"Back to home","back","quiet")}</section>${disclaimer}</div>`;
}
function chooseOutcome(){
  const [symptom,fall,mobility,alert]=state.answers;
  return symptom===1?"pause":symptom===2||fall===2?"unsure":fall===1?"falls":alert!==0?"weather":mobility!==0?"support":"activity";
}
function outcome(){
  const [title,desc,card]=outcomes[state.outcome||"unsure"];
  const caution = !card;
  return `<div class="narrow"><div class="eyebrow">YOUR NEXT STEP</div><section class="panel ${caution?"peach":"tint"}"><div class="kicker">${state.demo?"SAMPLE PROFILE":"CHECK-IN SUMMARY"}</div><h1>${title}</h1><p>${desc}</p><div class="tools">${btn("Listen to this","read-action","secondary")}${card?btn("Open source card","open-card","secondary"):""}${btn("Start again","begin","quiet")}</div><p class="status minor" role="status" id="audio-status"></p></section>
  ${card?'<p class="banner">The check-in follows fixed rules. The source library can help you explore general information.</p>':""}${disclaimer}</div>`;
}
function library(){
  const card=cards[state.topic];
  return `<div class="narrow"><div class="eyebrow">THE SOURCE LIBRARY</div><h1>Evidence in plain English.</h1><div class="topic">${Object.entries(cards).map(([id,c])=>`<button type="button" class="tab-btn" data-act="topic" data-topic="${id}" aria-pressed="${id===state.topic}">${c.label}</button>`).join("")}</div>
  <article class="panel mist"><div class="kicker">${card.source}</div><h2>${card.label}</h2><p>${card.body}</p><a class="card-link" href="${card.url}" target="_blank" rel="noopener noreferrer">View original source</a>
  <div class="tools">${btn("Listen to the card","read-card","secondary")}<button type="button" class="btn secondary" data-voice-start>Ask by voice</button></div><p class="status minor" role="status" id="audio-status"></p></article>
  <section class="panel voice-card" id="voice-card" hidden aria-label="Voice search">
  <div class="kicker">VOICE SEARCH</div><h2>Find a guide</h2>
  <p id="voice-help">Ask for a guide about fall prevention, balance or local weather.</p>
  <div class="voice-listening" id="voice-visual" hidden aria-hidden="true"><i></i><i></i><i></i><i></i><i></i></div>
  <p class="status" id="voice-status" role="status"></p>
  <div class="voice-transcript" id="voice-transcript" hidden></div>
  <div class="tools"><button type="button" class="btn" data-voice-stop hidden>Done speaking</button><button type="button" class="btn secondary" data-voice-confirm hidden>Find guide</button></div>
  <div id="voice-result"></div></section>
  <section class="panel"><div class="kicker">LIBRARY ASSISTANT</div><h2>Find the right topic.</h2><p>Choose a topic to find a guide in the library.</p>
  <div class="actions">${btn("Home safety after a fall","faq-falls","secondary")}${btn("Activity and balance","faq-activity","secondary")}${btn("Outdoor conditions","faq-weather","secondary")}</div><div id="faq-result" role="status"></div></section>${disclaimer}</div>`;
}
function displayCapacity(){
  const indices=[5,10,15,20,25,30,40,50];
  const slider=document.querySelector("#capacity");
  if(!slider)return;
  state.capacity=indices[Number(slider.value)];
  const row=data.find(x=>x.capacity===state.capacity);
  document.querySelector("#choice-capacity").textContent=state.capacity+"%";
  slider.setAttribute("aria-valuetext",state.capacity+" percent");
  document.querySelector("#coverage").innerHTML=row?[
    ["Frozen US",row.frozen,""],["Local update",row.updated,"update"],["Random",row.capacity,"random"]
  ].map(([l,v,c])=>`<div class="metric"><span>${l}</span><div class="meter ${c}"><span style="width:${v}%"></span></div><strong class="meter-value">${v.toFixed(1)}%</strong></div>`).join("")+
  `<p class="minor">At this capacity, the local ranking covers ${row.updated.toFixed(1)}% of people who reported a follow-up fall.</p>`:'<p>Study data are unavailable.</p>';
}
function study(){
  return `<div class="narrow"><div class="eyebrow">CHARLS 2018–2020 · RESEARCH</div><h1>Who could an assessment reach?</h1>
  <p>Explore a hypothetical allocation of assessment slots among 6,119 cohort participants. This is not a personal score.</p>
  <section class="panel"><label for="capacity">Assessment capacity</label><div id="choice-capacity" class="big-number"></div>
  <input id="capacity" class="range" type="range" min="0" max="7" value="${[5,10,15,20,25,30,40,50].indexOf(state.capacity)}" step="1"><div id="coverage" aria-live="polite"></div>
  <p class="minor">Bars show the share of follow-up fallers included. The local model was evaluated in held-out communities within CHARLS. The analysis did not measure service uptake or falls prevented.</p></section>
  <section class="panel tint"><h2>What informed the design?</h2><p>US survey and surveillance studies informed the topics. An English-language synthetic benchmark informed the separation of fixed actions and evidence. This phone interface has not been evaluated with older adults.</p></section>${disclaimer}</div>`;
}
function render(focus=true) {
  const page = (location.hash.slice(1)||"home").toLowerCase();
  screen.innerHTML = ({home,check,result:outcome,library,study}[page]||home)();
  for (const a of document.querySelectorAll(".tabs a")) {
    if(a.dataset.tab===(page==="result"?"check":page)) a.setAttribute("aria-current","page");
    else a.removeAttribute("aria-current");
  }
  if(page==="study"){displayCapacity();document.querySelector("#capacity").addEventListener("input",displayCapacity);}
  if(focus){
    const scroller=document.querySelector(".phone-scroll");
    if(scroller)scroller.scrollTop=0;
    window.scrollTo(0,0);
    screen.focus({preventScroll:true});
  }
}
function stopAudio(){
  if(state.audio){state.audio.pause();URL.revokeObjectURL(state.audio.src);state.audio=null;}
  if("speechSynthesis" in window) speechSynthesis.cancel();
}
async function play(kind, topic, target="#audio-status"){
  const status=document.querySelector(target);
  const key=kind==="card"?(topic||state.topic):(state.outcome||"unsure");
  const sentence=kind==="card"?cards[key].body:outcomes[key].slice(0,2).join(". ");
  stopAudio(); status.textContent="Preparing audio…";
  if(kind==="card") {
    try{
      const response=await fetch("/api/speech",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({topic:key}),signal:AbortSignal.timeout(13000)});
      if(response.ok && response.headers.get("Content-Type").startsWith("audio/") && status.isConnected){
        const audio=new Audio(URL.createObjectURL(await response.blob()));
        state.audio=audio;await audio.play();
        status.textContent="Playing audio…";
        audio.addEventListener("ended",()=>{if(status.isConnected)status.textContent="Finished reading.";},{once:true});
        return;
      }
    }catch{}
  }
  if(!status.isConnected)return;
  if(!("speechSynthesis" in window)){status.textContent="Audio unavailable. The full text is shown above.";return;}
  const speech=new SpeechSynthesisUtterance(sentence);speech.lang="en-US";speech.rate=.86;
  speech.onstart=()=>status.textContent="Playing · device voice";
  speech.onend=()=>status.textContent="Finished reading.";
  speech.onerror=()=>status.textContent="Audio unavailable. The full text is shown above.";
  speechSynthesis.speak(speech);status.textContent="Starting device voice…";
}
async function faq(id){
  const result=document.querySelector("#faq-result");
  result.textContent="Finding a source card…";
  let topic=id, provider="Local library";
  try{
    const response=await fetch("/api/topic",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({example:id}),signal:AbortSignal.timeout(12500)});
    const item=await response.json();
    if(cards[item.topic])topic=item.topic;
    if(["DeepSeek","DashScope"].includes(item.provider))provider=item.provider+" · source selection";
  }catch{}
  if(!result.isConnected)return;
  result.innerHTML=`<article class="result-box"><div class="kicker">${provider}</div><h3>${cards[topic].label}</h3><p>${cards[topic].body}</p><a class="card-link" href="${cards[topic].url}" target="_blank" rel="noopener noreferrer">View source</a><div>${btn("Show source card","chosen-"+topic,"secondary")}</div></article>`;
}
document.addEventListener("click",e=>{
  const el=e.target.closest("[data-act]");if(!el)return;
  const action=el.dataset.act;
  if(action==="begin"||action==="sample"){stopAudio();state.step=0;state.answers=[];state.outcome=null;state.demo=action==="sample";location.hash="#check";render();}
  else if(action==="back"){if(state.step>0){state.answers=state.answers.slice(0,--state.step);render();}else location.hash="#home";}
  else if(action==="answer"){state.answers[state.step]=Number(el.dataset.option);if(state.step===0 && state.answers[0]!==0){state.outcome=chooseOutcome();location.hash="#result";}else if(state.step===3){state.outcome=chooseOutcome();location.hash="#result";}else{state.step++;render();}}
  else if(action==="open-card"){state.topic=outcomes[state.outcome][2];location.hash="#library";}
  else if(action==="topic"||action.startsWith("chosen-")){stopAudio();state.topic=el.dataset.topic||action.slice(7);render();}
  else if(action==="read-card"||action==="read-action"){play(action==="read-card"?"card":"action");}
  else if(action.startsWith("faq-")){faq(action.slice(4));}
});
window.addEventListener("hashchange",()=>{stopAudio();render();});
if("serviceWorker" in navigator) navigator.serviceWorker.register("/sw.js").catch(()=>{});
render();
