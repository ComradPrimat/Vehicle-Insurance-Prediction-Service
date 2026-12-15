"""Private portrait service. Only send the explicitly selected provider a fixed prompt."""
import base64
import binascii
import asyncio
import logging
import os
import secrets
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi import FastAPI, HTTPException, Response
from .poster_contract import Poster

app = FastAPI(title="Portrait service")
busy = asyncio.Lock()
SCENES = {
    'alpine': 'on a winding road beside a glacial lake, blue mountain peaks, pale morning light',
    'city': 'on a wet Tokyo street at blue hour, cinematic reflections, deep midnight blue',
    'coast': 'on a coastal highway, turquoise sea, sunny California cliffs, clear sky',
}


FINISHES = {
    'graphite': 'matte graphite',
    'silver': 'brushed silver',
    'blue': 'cobalt blue enamel',
    'onyx': 'polished midnight blue with fine platinum trim',
    'champagne': 'satin champagne with muted gold trim',
}


def portrait_prompt(spec):
    subject = 'man' if spec.gender == 'Male' else 'woman'
    tailoring = 'vintage driving coat' if spec.era == 'classic' else 'minimal tailored driving jacket'
    return (
        f'Luxury automotive campaign, cinematic editorial portrait of one adult {subject} '
        f'in their {spec.decade}s. Tight head and shoulders crop, three-quarter view, eyes in focus, '
        f'relaxed expression, seated behind the wheel in a {FINISHES[spec.trim]} coupe. '
        f'Dark {tailoring}, soft reflections in the side window, {SCENES[spec.scene]} outside. '
        'A real human face dominates the frame. Graphite shadows, cool silver rim lighting, '
        'a single restrained cobalt accent, fine grain, rich tonal detail, refined studio photography. '
        'No text, no logo, no typography.'
    )


def cloud_ready():
    return bool(os.getenv('CLOUDFLARE_ACCOUNT_ID') and os.getenv('CLOUDFLARE_API_TOKEN')
                and os.getenv('CLOUDFLARE_WORKERS_FREE_CONFIRMED') == '1')


@app.get('/api/poster/providers')
async def providers():
    return {'flux': cloud_ready(), 'sd-turbo': bool(os.getenv('SD_TURBO_DIR'))}


async def flux(spec):
    if not cloud_ready():
        raise HTTPException(503, 'Аккаунт Workers Free не подключён.')
    import httpx
    account = os.environ['CLOUDFLARE_ACCOUNT_ID']
    url = (f'https://api.cloudflare.com/client/v4/accounts/{account}/ai/run/'
           '@cf/black-forest-labs/flux-1-schnell')
    try:
        async with httpx.AsyncClient(timeout=45, trust_env=False) as client:
            res = await client.post(url, json={'prompt': portrait_prompt(spec), 'steps': 4},
                                    headers={'Authorization': 'Bearer ' + os.environ['CLOUDFLARE_API_TOKEN']})
            if res.status_code == 429:
                raise HTTPException(429, 'Лимит запросов Cloudflare.')
            res.raise_for_status()
            payload = res.json()
            if not payload.get('success'):
                raise ValueError('Request rejected')
            content = base64.b64decode(payload['result']['image'], validate=True)
            if not content.startswith(b'\xff\xd8\xff'):
                raise ValueError('Invalid JPEG')
    except (httpx.HTTPError, ValueError, KeyError, TypeError, binascii.Error, AttributeError) as exc:
        raise HTTPException(502, 'Не удалось получить изображение FLUX.') from exc
    return Response(content, media_type='image/jpeg', headers={'Cache-Control':'no-store'})


def command(root, target, spec):
    prompt = portrait_prompt(spec)
    return [
        'systemd-run', '--user', '--wait', '--collect', '--quiet', '--unit=insurance-sd-render',
        '-p', 'MemoryMax=4608M', '-p', 'CPUQuota=300%', '-p', 'Nice=10',
        '-p', 'RuntimeMaxSec=150', '--working-directory=' + str(root),
        '--setenv=LD_LIBRARY_PATH=' + str(root / 'bin'),
        str(root / 'bin/sd-cli'), '-m', str(root / 'sd_turbo.safetensors'), '--type', 'q8_0',
        '--mmap', '--attn-type', 'flash', '-t', '3', '--steps', '1', '--cfg-scale', '1',
        '--sampling-method', 'euler_a', '--scheduler', 'sgm_uniform',
        '-W', '512', '-H', '512', '-s', str(secrets.randbelow(2**30)), '-p', prompt, '-o', str(target)
    ]


@app.post('/api/poster', response_class=Response)
async def poster(spec: Poster):
    if spec.provider == 'flux':
        return await flux(spec)
    if not os.getenv('SD_TURBO_DIR'):
        raise HTTPException(503, 'SD-Turbo не подключён.')
    if busy.locked():
        raise HTTPException(429, 'Генератор занят. Попробуйте через минуту.')
    root = Path(os.environ['SD_TURBO_DIR']).resolve()
    async with busy:
        with TemporaryDirectory(dir=root) as tmp:
            target = Path(tmp) / 'poster.png'
            proc = await asyncio.create_subprocess_exec(*command(root, target, spec))
            if await proc.wait() or not target.is_file():
                logging.error('Local renderer failed with exit code %s', proc.returncode)
                raise HTTPException(503, 'Не удалось создать портрет. Попробуйте ещё раз.')
            return Response(target.read_bytes(), media_type='image/png',
                            headers={'Cache-Control': 'no-store'})
