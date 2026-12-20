"""Local-only demo. No transcript storage or third-party requests."""
import json
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from src.predict import predict,artifacts

class Handler(BaseHTTPRequestHandler):
    def reply(self,code,data,kind='application/json'):
        self.send_response(code)
        self.send_header('Content-Type',kind)
        self.send_header('Cache-Control','no-store')
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        files={'/':('index.html','text/html; charset=utf-8'),'/src/styles.css':('src/styles.css','text/css')}
        files.update({'/'+str(f):(str(f),'font/ttf') for f in Path('fonts').glob('*.ttf')})
        if self.path not in files:
            return self.send_error(404)
        file,kind=files[self.path]
        self.reply(200,Path(file).read_bytes(),kind)

    def do_POST(self):
        if self.path!='/score':
            return self.send_error(404)
        try:
            n=int(self.headers.get('Content-Length',0))
            if not 0<n<=48000:
                raise ValueError('Enter an answer up to 12,000 characters.')
            result=predict(self.rfile.read(n).decode())
            self.reply(200,json.dumps(result).encode())
        except ValueError as exc:
            self.reply(400,json.dumps({'error':str(exc)}).encode())

if __name__=='__main__':
    artifacts()
    ThreadingHTTPServer(('0.0.0.0',8501),Handler).serve_forever()
