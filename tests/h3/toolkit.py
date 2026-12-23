"""Local worker for the two verified H3 graphs. No online services."""
import argparse, hashlib, json, os, re, socket, sys, time, traceback
from pathlib import Path
from urllib import request, error

import av
import numpy as np
import psutil
from PIL import Image
import serve

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
GIB = 2**30
http = request.build_opener(request.ProxyHandler({}))


def api(route, data=None, timeout=5):
    body = None if data is None else json.dumps(data).encode()
    try:
        with http.open('http://127.0.0.1:8197/'+route, body, timeout) as response:
            return json.load(response)
    except error.HTTPError as exc:
        raise RuntimeError(exc.read().decode(errors='replace')[:1000]) from exc


def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf8')


def prepare(scene):
    preset = scene['preset']
    if preset not in ('knight', 'dialogue','jaffa'):
        raise ValueError('Unknown preset')
    template = 'knight' if preset == 'jaffa' else preset
    graph = json.loads(Path(template+'-api.json').read_text(encoding='utf8'))
    if preset == 'jaffa':
        graph['4']['inputs'].update(width=896,height=512)
        del graph['18']['inputs']['audio'], graph['16'], graph['17']
    name = scene['name'].strip()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9 _-]{0,59}', name):
        raise ValueError('Use 1–60 letters, digits, spaces, underscores or hyphens. Start with a letter or digit.')
    seed = int(scene['seed'])
    if not 0 <= seed < 2**64:
        raise ValueError('Seed must be an unsigned 64-bit integer.')
    prompt = scene['prompt'].strip()
    if not prompt or prompt.count('<d>') != prompt.count('</d>'):
        raise ValueError('Check the prompt and dialogue tags.')
    src = Path(scene['image']).resolve()
    if src.suffix.lower() not in ('.png','.jpg','.jpeg','.webp'):
        raise ValueError('Choose a PNG, JPEG or WebP reference.')
    with Image.open(src) as im:
        im.verify()
    if src.parent != ROOT/'input':
        data = src.read_bytes()
        src = ROOT/'input'/('ref-'+hashlib.sha256(data).hexdigest()[:20]+src.suffix.lower())
        if not src.exists():
            src.write_bytes(data)
    for node, key, value in [('1','image',src.name), ('4','prompt',prompt),
                             ('10','noise_seed',seed), ('19','filename_prefix',name)]:
        graph[node]['inputs'][key] = value
    for node, key, folder in [('2','clip_name','text_encoders'),('2','projection','clip_projections'),
                              ('3','vae_name','vae'),('6','unet_name','diffusion_models'),
                              ('7','lora_name','loras'),('16','vae_name','vae')]:
        if node not in graph:
            continue
        model = Path('models')/folder/graph[node]['inputs'][key]
        if not model.is_file():
            raise FileNotFoundError(model)
    return graph


def inspect(path, silent=None):
    frames = samples = 0
    peak = 0.
    with av.open(str(path)) as clip:
        v = clip.streams.video[0]
        fps = float(v.average_rate)
        size = (v.codec_context.width,v.codec_context.height)
        has_audio = bool(clip.streams.audio)
        for frame in clip.decode(video=0):
            frames += 1
    if silent is None:
        silent = size == (896,512)
    if silent:
        if has_audio or size != (896,512) or frames != 124 or fps != 24:
            raise ValueError(f'Unexpected silent output: {size}, {frames} frames, {fps} fps, audio={has_audio}')
        return f'{frames} frames | 896 x 512 | 24 fps | {frames/fps:.2f}s | no audio track'
    with av.open(str(path)) as clip:
        for frame in clip.decode(audio=0):
            samples += frame.samples
            peak = max(peak,float(np.abs(frame.to_ndarray()).max()))
            rate = frame.sample_rate
    if not frames or not samples or not peak:
        raise ValueError('Missing video or empty audio')
    if size != (576,768) or frames != 124 or fps != 24 or abs(samples/rate-frames/fps) > .15:
        raise ValueError(f'Unexpected format or duration: {size}, {frames} frames, {fps} fps, {samples/rate:.2f}s audio')
    return f'{frames} frames | {size[0]} x {size[1]} | {fps:g} fps | {frames/fps:.2f}s | audio present'


def output_path(info):
    if info['status']['status_str'] != 'success':
        for event, details in info['status']['messages']:
            if event == 'execution_error':
                raise RuntimeError(details.get('exception_message','Render failed'))
        raise RuntimeError('Render interrupted or failed')
    video = info['outputs']['19']['images'][0]
    path = (ROOT/'output'/video['subfolder']/video['filename']).resolve()
    if not path.is_relative_to(ROOT/'output'):
        raise ValueError('Unexpected output location')
    return path


def render(folder, graph, check):
    start = time.monotonic()
    report = {}
    log = folder/'server.log'

    def update(stage, stats=None):
        ram = psutil.virtual_memory().available/GIB
        report['min_available_ram_gb'] = min(report.get('min_available_ram_gb',ram),ram)
        line = f'{int(time.monotonic()-start)}s | {stage} | RAM free {ram:.1f} GB'
        if stats and stats['devices']:
            device = stats['devices'][0]
            free = device['vram_free']/GIB
            report['min_free_vram_gb'] = min(report.get('min_free_vram_gb',free),free)
            line += f' | VRAM free {free:.1f} GB'
        if line != report.get('status'):
            if os.environ.get('H3_STUDIO') or stage in ('Starting local H3','Finished'):
                print(line,flush=True)
            report['status'] = line
            save(folder/'status.json',report)

    def alive():
        if (folder/'cancel').exists():
            raise InterruptedError('Cancelled')
        if proc.poll() is not None:
            raise RuntimeError('H3 stopped unexpectedly. Check server.log.')
        if time.monotonic()-start > 7200:
            raise TimeoutError('Two-hour render limit reached.')

    with socket.socket() as test:
        test.bind(('127.0.0.1',8197))
    update('Starting local H3')
    with log.open('wb') as stream:
        proc = serve.launch(stream)
        try:
            for _ in range(150):
                alive()
                try:
                    stats = api('system_stats',timeout=2)
                    break
                except OSError:
                    time.sleep(1)
            else:
                raise TimeoutError('Server startup timed out')
            parent = psutil.Process(proc.pid)
            if not any(c.laddr.port == 8197 and c.status == psutil.CONN_LISTEN
                       for process in [parent, *parent.children(recursive=True)]
                       for c in process.net_connections(kind='tcp')):
                raise RuntimeError('Cannot confirm ownership of port 8197')
            update('Checking nodes',stats)
            types = set(api('object_info',timeout=30))
            missing = {n['class_type'] for n in graph.values()} - types
            if missing:
                raise RuntimeError('Missing nodes: '+', '.join(sorted(missing)))
            if check:
                return 'Server and workflow nodes ready. No generation submitted.'
            alive()
            job = api('prompt',{'prompt':graph,'client_id':'local-h3-toolkit'},30)['prompt_id']
            report['job'] = job
            update('Loading models',stats)
            while True:
                alive()
                try:
                    history = api('history/'+job)
                    if job in history:
                        save(folder/'history.json',history)
                        path = output_path(history[job])
                        update('Checking video and audio')
                        summary = inspect(path, 'audio' not in graph['18']['inputs'])
                        report.update(output=str(path),checks=summary)
                        update('Finished')
                        return summary+'\n'+str(path)
                    stats = api('system_stats')
                except (TimeoutError,ConnectionError):
                    stats = None
                with log.open('rb') as f:
                    f.seek(max(0,log.stat().st_size-16384))
                    tail = f.read().decode(errors='replace')
                steps = re.findall(r'(\d+)/6 \[',tail)
                stage = 'Preparing image and models'
                if steps:
                    stage = 'Decoding' if steps[-1]=='6' else 'Sampling '+steps[-1]+'/6'
                update(stage,stats)
                for _ in range(5):
                    alive()
                    time.sleep(1)
        finally:
            if proc.poll() is None:
                proc.terminate()
            proc.wait()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action',choices=['check','render','inspect'])
    parser.add_argument('file',nargs='?',type=lambda s: Path(os.environ.get('H3_CALLER','.'))/s)
    args = parser.parse_args()
    if args.action == 'inspect':
        if not args.file:
            parser.error('Provide a video path.')
        print(inspect(args.file))
        return
    if args.action == 'render' and not args.file:
        parser.error('Provide a saved scene JSON file.')
    folder = ROOT/'runs'/time.strftime('%Y%m%d-%H%M%S-{}'.format(os.getpid()))
    folder.mkdir(parents=True)
    print('Run: '+str(folder),flush=True)
    try:
        scene = json.loads(args.file.read_text(encoding='utf-8-sig')) if args.file else dict(
            preset='knight',name='Check',seed=1163,image='input/knight.png',prompt='Check')
        save(folder/'scene.json',scene)
        graph = prepare(scene)
        save(folder/'workflow-api.json',graph)
        print(render(folder,graph,args.action=='check'),flush=True)
    except Exception as exc:
        (folder/'error.txt').write_text(traceback.format_exc(),encoding='utf8')
        print(str(exc).splitlines()[0][:220] or 'Check error.txt',flush=True)
        sys.exit(1)


if __name__ == '__main__':
    main()
