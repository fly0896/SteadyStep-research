import argparse
import getpass
import json
import os
import re
import threading
import webbrowser
from collections import Counter
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from voice_local import transcribe

BASE = Path(__file__).resolve().parent
WEB = BASE / "web"
EXAMPLES = {
    "falls":"Where can an older adult find a home fall-prevention checklist?",
    "activity":"Where can I read about balance and strengthening for older adults?",
    "weather":"Where can I check why local heat matters for outdoor activity?",
}
SPEECH = {
    "falls":"Ask a qualified health professional about fall prevention and which balance and strength activities fit your abilities. CDC has a home checklist and guides for older adults and caregivers.",
    "activity":"Physical activity guidance for older adults includes aerobic activity, muscle strengthening, and balance. The right starting point depends on your abilities and health.",
    "weather":"Pay attention to official local conditions and advice before outdoor activity. A past climate pattern does not tell you what conditions are like today.",
}
SECRET_NAMES = ("DEEPSEEK_API_KEY","DASHSCOPE_API_KEY","MINIMAX_API_KEY")
KEYS = {key:os.getenv(key,"") for key in SECRET_NAMES}
COUNTS = Counter()
LOCK = threading.Lock()
BUDGET = 30


def post(url, key, payload):
    with LOCK:
        if COUNTS["vendor_requests"] >= BUDGET:
            return {}, "request_limit"
        COUNTS["vendor_requests"] += 1
    try:
        request = Request(url, json.dumps(payload).encode(), {"Authorization":"Bearer "+key,"Content-Type":"application/json"})
        with urlopen(request,timeout=7) as response:
            return json.loads(response.read(4_000_000)), "http_200"
    except HTTPError as error:
        return {}, f"http_{error.code}"
    except Exception as error:
        return {}, type(error).__name__


def use_chat(example, provider):
    if provider=="DeepSeek":
        key=KEYS["DEEPSEEK_API_KEY"]
        url="https://api.deepseek.com/chat/completions"
        model="deepseek-flash"
        variant={"thinking":{"type":"disabled"}}
    else:
        key=KEYS["DASHSCOPE_API_KEY"]
        url="https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
        model="qwen-flash"
        variant={"enable_thinking":False}
    if not key:
        return None,"not_configured"
    payload = {"model":model,"messages":[{"role":"system","content":"Classify the reference topic. Reply with a single word: falls, activity, or weather. Do not answer the question."},{"role":"user","content":EXAMPLES[example]}],"max_tokens":20,**variant}
    value, status=post(url,key,payload)
    try:
        label=value["choices"][0]["message"]["content"].strip().lower().strip(".")
    except (KeyError,IndexError,AttributeError,TypeError):
        return None,status if status!="http_200" else "response_unusable"
    return (label,"ok") if label==example else (None,"routing_mismatch")


def speech(topic):
    key=KEYS["MINIMAX_API_KEY"]
    if not key:
        return None,"not_configured"
    body={"model":"speech-2.8-turbo","text":SPEECH[topic],"stream":False,"language_boost":"English","voice_setting":{"voice_id":"English_expressive_narrator","speed":.9,"vol":1,"pitch":0},"audio_setting":{"sample_rate":32000,"format":"mp3","channel":1},"output_format":"hex"}
    value,status=post("https://api.minimaxi.com/v1/t2a_v2",key,body)
    try:
        audio=bytes.fromhex(value["data"]["audio"])
        if audio and len(audio)<2_000_000:
            return audio,"ok"
    except (KeyError,ValueError,TypeError):
        pass
    code=(value.get("base_resp") or {}).get("status_code")
    return None,f"vendor_{code}" if isinstance(code,int) and code else status if status!="http_200" else "response_unusable"


class Handler(SimpleHTTPRequestHandler):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,directory=str(WEB),**kwargs)

    def log_message(self,*args):
        pass

    def list_directory(self,path):
        self.send_error(404)

    def end_headers(self):
        self.send_header("X-Content-Type-Options","nosniff")
        self.send_header("Referrer-Policy","no-referrer")
        self.send_header("Cache-Control","no-store")
        super().end_headers()

    def send(self,code,data,mime="application/json"):
        body=data if isinstance(data,bytes) else json.dumps(data,separators=(",",":")).encode()
        self.send_response(code)
        self.send_header("Content-Length",str(len(body)))
        self.send_header("Content-Type",mime)
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError,ConnectionAbortedError,ConnectionResetError):
            pass

    def do_POST(self):
        if self.headers.get("Origin") != f"http://{self.headers.get('Host')}":
            return self.send(403,{"error":"origin"})
        if self.path == "/api/transcribe":
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if self.headers.get_content_type() != "application/octet-stream" or not 8000 <= size <= 256000 or size % 2:
                    return self.send(400, {"error":"invalid audio"})
                self.connection.settimeout(8)
                pcm = self.rfile.read(size)
                if len(pcm) != size:
                    return self.send(400, {"error":"incomplete audio"})
                text = transcribe(pcm)
            except (ImportError, OSError, RuntimeError, ValueError):
                return self.send(503, {"error":"local recognition unavailable"})
            if text is None:
                return self.send(503, {"error":"local recognition unavailable"})
            return self.send(200, {"text":text})
        try:
            length=int(self.headers.get("Content-Length","0"))
            if not 0<length<=256 or self.headers.get_content_type()!="application/json":
                raise ValueError()
            body=json.loads(self.rfile.read(length))
            if not isinstance(body,dict) or len(body)!=1:
                raise ValueError()
        except (ValueError,TypeError):
            return self.send(400,{"error":"invalid request"})
        if self.path=="/api/topic":
            example=body.get("example")
            if not isinstance(example,str) or example not in EXAMPLES:
                return self.send(400,{"error":"unknown example"})
            for vendor in ("DeepSeek","DashScope"):
                result,status=use_chat(example,vendor)
                if status!="not_configured":
                    print(f"topic | {vendor} | {status}",flush=True)
                if result:
                    return self.send(200,{"topic":result,"provider":vendor})
            return self.send(200,{"topic":example,"provider":"Local library"})
        if self.path=="/api/speech":
            topic=body.get("topic")
            if not isinstance(topic,str) or topic not in SPEECH:
                return self.send(400,{"error":"unknown topic"})
            audio,status=speech(topic)
            if status!="not_configured":
                print(f"speech | MiniMax | {status}",flush=True)
            return self.send(200,audio,"audio/mpeg") if audio else self.send(503,{"error":"device fallback"})
        return self.send(404,{"error":"unknown operation"})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--port",type=int,default=8765)
    parser.add_argument("--keys",action="store_true",help="enter optional provider credentials without echo")
    parser.add_argument("--lan",action="store_true",help="serve the local-only edition on the trusted local network; cloud keys are disabled")
    parser.add_argument("--open",action="store_true",help="open the browser after the server starts")
    args=parser.parse_args()
    if args.lan:
        KEYS.clear()
        KEYS.update({key:"" for key in SECRET_NAMES})
    elif args.keys:
        for variable in SECRET_NAMES:
            KEYS[variable]=getpass.getpass(f"{variable} (Enter to skip): ").strip()
    with ThreadingHTTPServer(("0.0.0.0" if args.lan else "127.0.0.1",args.port),Handler) as server:
        print(f"SteadyStep · http://127.0.0.1:{args.port}",flush=True)
        if args.lan:
            print("LAN edition: open http://<this-PC-LAN-IP>:"+str(args.port)+" on a device on the same trusted network.",flush=True)
        if args.open:
            threading.Timer(.4,webbrowser.open,args=(f"http://127.0.0.1:{args.port}",)).start()
        server.serve_forever()
