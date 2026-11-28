"use strict";

let capture=null;
let confirmedTopic=null;

function resample(chunks, rate) {
  const count=chunks.reduce((sum,chunk)=>sum+chunk.length,0);
  const source=new Float32Array(count);
  let pos=0;
  for(const chunk of chunks){source.set(chunk,pos);pos+=chunk.length;}
  const ratio=rate/16000;
  const output=new Int16Array(Math.min(128000,Math.floor(count/ratio)));
  for(let i=0;i<output.length;i++){
    const start=Math.floor(i*ratio), end=Math.min(count,Math.max(start+1,Math.floor((i+1)*ratio)));
    let value=0;
    for(let offset=start;offset<end;offset++)value+=source[offset];
    output[i]=Math.round(Math.min(1,Math.max(-1,value/(end-start)))*32767);
  }
  return output.buffer;
}

function matchTopic(text){
  if(/\b(fall|falls|falling|fell|trip hazards?)\b/i.test(text))return "falls";
  if(/\b(heat|weather|temperature|air quality|outdoor conditions)\b/i.test(text))return "weather";
  if(/\b(balance|strength|exercise|activity|walking)\b/i.test(text))return "activity";
  return null;
}

function endCapture() {
  const current=capture;
  capture=null;
  if(!current)return null;
  clearTimeout(current.timeout);
  current.stream.getTracks().forEach(track=>track.stop());
  current.context.close().catch(()=>{});
  return current;
}

async function startVoice(){
  if(capture)return;
  stopAudio();
  const panel=document.querySelector("#voice-card");
  if(!panel)return;
  panel.hidden=false;
  panel.querySelector("#voice-result").replaceChildren();
  panel.querySelector("#voice-transcript").hidden=true;
  panel.querySelector("[data-voice-confirm]").hidden=true;
  const status=panel.querySelector("#voice-status");
  const start=document.querySelector("[data-voice-start]");
  status.textContent="Opening microphone…";
  confirmedTopic=null;
  start.disabled=true;
  let context, stream;
  try{
    if(!navigator.mediaDevices?.getUserMedia || !window.AudioContext)throw new Error();
    context=new AudioContext();
    await context.resume();
    stream=await navigator.mediaDevices.getUserMedia({audio:{channelCount:1},video:false});
    if(!panel.isConnected)throw new Error();
    await context.audioWorklet.addModule("/mic-worklet.js");
    const tap=new AudioWorkletNode(context,"steadystep-mic");
    const mute=context.createGain();mute.gain.value=0;
    context.createMediaStreamSource(stream).connect(tap).connect(mute).connect(context.destination);
    const chunks=[];
    tap.port.onmessage=e=>{if(capture?.context===context)chunks.push(e.data);};
    capture={context,stream,chunks,panel,timeout:setTimeout(finishVoice,7800)};
    panel.querySelector("#voice-visual").hidden=false;
    panel.querySelector("[data-voice-stop]").hidden=false;
    status.textContent="Listening…";
    panel.scrollIntoView({block:"center"});
  }catch{
    stream?.getTracks().forEach(track=>track.stop());
    context?.close().catch(()=>{});
    status.textContent="Microphone unavailable. You can choose a topic below.";
    start.disabled=false;
    if(panel.isConnected)panel.scrollIntoView({block:"center"});
  }
}

async function finishVoice(){
  const current=endCapture();
  if(!current?.panel.isConnected)return;
  const panel=current.panel;
  const status=panel.querySelector("#voice-status");
  const transcript=panel.querySelector("#voice-transcript");
  panel.querySelector("#voice-visual").hidden=true;
  panel.querySelector("[data-voice-stop]").hidden=true;
  status.textContent="Checking what you said…";
  try{
    const bytes=resample(current.chunks,current.context.sampleRate);
    if(bytes.byteLength<8000)throw new Error();
    const response=await fetch("/api/transcribe",{method:"POST",headers:{"Content-Type":"application/octet-stream"},body:bytes,signal:AbortSignal.timeout(7500)});
    if(!response.ok)throw new Error();
    const {text}=await response.json();
    if(!panel.isConnected)return;
    if(text){
      transcript.textContent=text.charAt(0).toUpperCase()+text.slice(1);
      transcript.hidden=false;
    }
    confirmedTopic=matchTopic(text||"");
    status.textContent=confirmedTopic?"Is this what you asked?":"No matching guide. Try again or choose a topic below.";
    panel.querySelector("[data-voice-confirm]").hidden=!confirmedTopic;
  }catch{
    status.textContent="Speech could not be read. You can choose a topic below.";
  }finally{
    const start=document.querySelector("[data-voice-start]");
    if(start)start.disabled=false;
  }
}

function confirmVoice(){
  const card=cards[confirmedTopic];
  const panel=document.querySelector("#voice-card");
  if(!card||!panel)return;
  panel.querySelector("#voice-status").textContent="Guide found";
  panel.querySelector("[data-voice-confirm]").hidden=true;
  panel.querySelector("#voice-result").innerHTML=`<article class="result-box"><div class="kicker">${card.source}</div><h3>${card.label}</h3><p>${card.body}</p><a class="card-link" href="${card.url}" target="_blank" rel="noopener noreferrer">View original source</a><p class="status minor" id="voice-audio-status" role="status"></p></article>`;
  panel.querySelector("#voice-result").scrollIntoView({block:"nearest"});
  play("card",confirmedTopic,"#voice-audio-status");
}

document.addEventListener("click",e=>{
  if(capture && !capture.panel.isConnected)endCapture();
  if(e.target.closest("[data-voice-start]"))startVoice();
  else if(e.target.closest("[data-voice-stop]"))finishVoice();
  else if(e.target.closest("[data-voice-confirm]"))confirmVoice();
});
window.addEventListener("hashchange",()=>{endCapture();confirmedTopic=null;});
window.addEventListener("pagehide",endCapture);
