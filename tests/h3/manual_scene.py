import sys, time, urllib.request, json
from pathlib import Path
import psutil
import serve
root=Path(__file__).resolve().parent
url='http://127.0.0.1:8197/'
def server():
    try:
        pid=int((root/'manual.pid').read_text(encoding='utf-8-sig').strip())
        parent=psutil.Process(pid)
        for p in reversed([parent]+parent.children(recursive=True)):
            cmd=p.cmdline()
            if '--base-directory' in cmd and Path(cmd[cmd.index('--base-directory')+1]).resolve()==root and '--port' in cmd and cmd[cmd.index('--port')+1]=='8197' and any(v.endswith('main.py') for v in cmd):
                return p
    except (OSError,ValueError,psutil.Error):pass
def query(endpoint):
    with urllib.request.urlopen(url+endpoint,timeout=3) as f:return json.load(f)
def main():
    p=server()
    if '--stop' in sys.argv:
        if not p:
            print('Manual server not found. No changes.');return
        if not any(c.laddr.port==8197 and c.status=='LISTEN' for c in p.net_connections(kind='tcp')):
            sys.exit('Unable to verify server. No changes.')
        q=query('queue')
        if q['queue_running'] or q['queue_pending']:sys.exit('Queue is busy. Finish your jobs before stopping.')
        print('Verified dedicated manual server',p.pid)
        if '--check' not in sys.argv:p.terminate()
        return
    if not p:
        import socket
        with socket.socket() as test:test.bind(('127.0.0.1',8197))
        with (root/'manual-server.log').open('w') as log:
            proc=serve.launch(log)
        (root/'manual.pid').write_text(str(proc.pid))
        for _ in range(120):
            if proc.poll() is not None:sys.exit('See manual-server.log')
            try:query('queue');break
            except OSError:time.sleep(1)
        else:sys.exit('H3 is still starting. Try opening again in a minute.')
    import webbrowser
    webbrowser.open_new_tab(url+'#paper-birds-002')
if __name__=='__main__':main()

