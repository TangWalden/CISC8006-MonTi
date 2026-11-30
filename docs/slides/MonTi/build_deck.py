"""Package the current editable introduction deck without discarding browser edits.

Default: read the document embedded in the HTML, then sync the JSON, notes and
manifest. With --from-json, import the edited companion JSON into the same HTML
shell. Embedded runtime blocks and fonts are retained byte for byte.
"""
from argparse import ArgumentParser
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from uuid import uuid4

HERE = Path(__file__).resolve().parent
HTML = HERE / 'MonTi_Introduction.bento.html'
JSON = HERE / 'MonTi_Introduction.bento.json'
DOC = re.compile(
    r'(<script\b(?=[^>]*\bid=[\"\x27]bento-doc[\"\x27])[^>]*>)(.*?)(</script\s*>)',
    re.I | re.S,
)


def validate(deck):
    """Check packaging invariants; use the browser for typography/layout QA."""
    assert deck['format'] == 'bento/slides'
    width, height = deck['size']['width'], deck['size']['height']
    slide_ids = set()
    for slide in deck['slides']:
        assert slide['id'] not in slide_ids, slide['id']
        slide_ids.add(slide['id'])
        element_ids = set()
        for element in slide['elements']:
            assert element['id'] not in element_ids, (slide['id'], element['id'])
            element_ids.add(element['id'])
            assert 0 <= element['x'] and 0 <= element['y']
            assert element['w'] > 0 and element['h'] > 0
            assert element['x'] + element['w'] <= width + 1, element['id']
            assert element['y'] + element['h'] <= height + 1, element['id']
        assert slide.get('notes'), slide['id']


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--from-json', action='store_true',
                        help='Import the companion JSON; otherwise preserve HTML edits.')
    args = parser.parse_args()
    source = HTML.read_text()
    match = DOC.search(source)
    if match is None:
        raise ValueError('The existing HTML does not contain a Bento document.')
    deck = json.loads(JSON.read_text() if args.from_json else match[2])
    validate(deck)
    # Local copies must not rejoin an old CRDT room and restore deleted objects.
    if deck.pop('collab', None) is not None:
        # An old tab can also send snapshots through a local BroadcastChannel.
        deck['docId'] = str(uuid4())
    if args.from_json:
        deck['modified'] = datetime.now(timezone.utc).isoformat(timespec='seconds')
    serialized = json.dumps(deck, ensure_ascii=False, separators=(',', ':')).replace('<', '\\u003c')
    HTML.write_text(source[:match.start(2)] + '\n' + serialized + '\n    ' + source[match.end(2):])
    JSON.write_text(json.dumps(deck, ensure_ascii=False, indent=2) + '\n')

    duration = sum(s.get('durationSeconds', 0) for s in deck['slides'])
    minutes, seconds = divmod(duration, 60)
    rehearsal = [deck['title'], f"{len(deck['slides'])} slides, {duration} seconds ({minutes} minutes {seconds} seconds)",
                 'English slides, Chinese speaking notes. Leave about 7 minutes for the second speaker.',
                 '', 'Suggested narrative: background / animation preview / reproduction / motivation / design.', '']
    for number, slide in enumerate(deck['slides'], 1):
        rehearsal += [f"{number:02d}. {slide['name']}", slide['notes'], '']
    (HERE / 'speaker_notes.txt').write_text('\n'.join(rehearsal) + '\n')
    (HERE / 'OPEN_ME.txt').write_text(
        'Open MonTi_Introduction.bento.html in Chrome or Edge. No server or network is required.\n'
        'Click Slideshow to present. Text, tables and native diagrams are editable in Bento.\n'
        'Slides 3 and 6 contain embedded GIFs. Their SVG sources live in assets/.\n'
        f'speaker_notes.txt contains Chinese notes, timings and sources. Target time: {minutes} min {seconds:02d} sec.\n'
        'After saving browser edits, run python docs/slides/MonTi/build_deck.py to sync the JSON and notes.\n'
        'After editing the companion JSON instead, run the same command with --from-json.\n'
        'Packaging saves an independent local deck, so an old shared room cannot restore removed elements.\n'
        'The historical ML environment is described on slide 4. No neural experiments were rerun.\n'
    )
    sources = list(dict.fromkeys(
        line for slide in deck['slides']
        for line in slide['notes'].split('Sources:\n', 1)[-1].splitlines() if line.strip()
    ))
    manifest = dict(title=deck['title'], slides=len(deck['slides']), duration_seconds=duration,
                    content_source=HTML.name, companion_json=JSON.name,
                    sha256=hashlib.sha256(HTML.read_bytes()).hexdigest(),
                    sources=sources)
    (HERE / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k: manifest[k] for k in ['title', 'slides', 'duration_seconds', 'sha256']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
