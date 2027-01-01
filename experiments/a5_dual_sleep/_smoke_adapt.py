"""Short smoke: CAP16 short-QA concurrency + adaptive hold on dense media."""
import argparse
import base64
import io
import json
import threading
import time
import urllib.request

from PIL import Image


def post(url, body, timeout=300):
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(),
        headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return response.status, response.read()


def scrape_running(base):
    try:
        with urllib.request.urlopen(base + '/metrics', timeout=5) as response:
            text = response.read().decode(errors='replace')
    except Exception:  # noqa: BLE001
        return None
    value = None
    for line in text.splitlines():
        if line.startswith('vllm:num_requests_running'):
            try:
                value = float(line.rsplit(' ', 1)[1])
            except ValueError:
                pass
    return value


def qa_worker(llm, deadline, stats, max_tokens=256):
    url = llm + '/v1/chat/completions'
    body = {'model': 'qwen3.8', 'max_tokens': max_tokens, 'temperature': 0,
            'messages': [{'role': 'user',
                          'content': 'Count from one to sixty in words.'}]}
    while time.monotonic() < deadline:
        try:
            post(url, body, timeout=60)
            with stats['lock']:
                stats['ok'] += 1
        except Exception:  # noqa: BLE001
            with stats['lock']:
                stats['fail'] += 1


def monitor(llm, stop, out):
    peak = 0.0
    while not stop.is_set():
        value = scrape_running(llm)
        if value is not None:
            peak = max(peak, value)
        time.sleep(0.5)
    out['peak_running'] = peak


def bg_worker(llm, stop, stats):
    url = llm + '/v1/chat/completions'
    body = {'model': 'qwen3.8', 'max_tokens': 256, 'temperature': 0,
            'messages': [{'role': 'user',
                          'content': 'Count from one to sixty in words.'}]}
    while not stop.is_set():
        try:
            post(url, body, timeout=120)
            with stats['lock']:
                stats['ok'] += 1
        except Exception:  # noqa: BLE001
            with stats['lock']:
                stats['fail'] += 1


def one_media(vlm, hint, image_b64):
    try:
        post(hint, {'target': 'vlm'}, timeout=180)
    except Exception:  # noqa: BLE001
        pass
    body = {'model': 'qwen3.8', 'max_tokens': 16, 'temperature': 0,
            'messages': [{'role': 'user', 'content': [
                {'type': 'image_url',
                 'image_url': {'url': 'data:image/png;base64,' + image_b64}},
                {'type': 'text', 'text': 'Describe the image briefly.'}]}]}
    try:
        post(vlm + '/v1/chat/completions', body, timeout=300)
        return True
    except Exception:  # noqa: BLE001
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--llm', default='http://127.0.0.1:8041')
    parser.add_argument('--vlm', default='http://127.0.0.1:8040')
    parser.add_argument('--hint', default='http://127.0.0.1:8080/hint')
    parser.add_argument('--qa-s', type=float, default=120)
    parser.add_argument('--qa-workers', type=int, default=16)
    parser.add_argument('--qa-max-tokens', type=int, default=256)
    parser.add_argument('--bg-workers', type=int, default=16)
    args = parser.parse_args()

    image = Image.new('RGB', (256, 256), (200, 60, 60))
    buffer = io.BytesIO()
    image.save(buffer, format='PNG')
    image_b64 = base64.b64encode(buffer.getvalue()).decode()

    stats = {'ok': 0, 'fail': 0, 'lock': threading.Lock()}
    monitor_out = {}
    stop = threading.Event()
    watcher = threading.Thread(target=monitor,
                               args=(args.llm, stop, monitor_out), daemon=True)
    watcher.start()
    deadline = time.monotonic() + args.qa_s
    workers = [threading.Thread(target=qa_worker,
                                args=(args.llm, deadline, stats,
                                      args.qa_max_tokens))
               for _ in range(args.qa_workers)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    stop.set()
    watcher.join(timeout=10)

    # A background LLM load keeps capacity pressure on so the controller
    # actually sleeps the VLM between media requests (hold cycles).
    bg_stats = {'ok': 0, 'fail': 0, 'lock': threading.Lock()}
    bg_stop = threading.Event()
    bg_threads = [threading.Thread(target=bg_worker, args=(args.llm, bg_stop, bg_stats))
                  for _ in range(args.bg_workers)]
    for thread in bg_threads:
        thread.start()
    media_ok = 0
    for _ in range(10):
        if one_media(args.vlm, args.hint, image_b64):
            media_ok += 1
        time.sleep(6)
    for _ in range(2):
        if one_media(args.vlm, args.hint, image_b64):
            media_ok += 1
        time.sleep(8)
    # Two long silences, each followed by one request: sparse streak -> decay.
    for _ in range(2):
        time.sleep(90)
        if one_media(args.vlm, args.hint, image_b64):
            media_ok += 1
    bg_stop.set()
    for thread in bg_threads:
        thread.join(timeout=60)
    time.sleep(15)

    print('SMOKE_SUMMARY ' + json.dumps({
        'qa_ok': stats['ok'], 'qa_fail': stats['fail'],
        'peak_running': monitor_out.get('peak_running', 0),
        'media_ok': media_ok}), flush=True)


if __name__ == '__main__':
    main()
