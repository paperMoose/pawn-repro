import os, re
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
src = open(os.path.join(HERE, 'vecviews.js')).read()
body = re.sub(r'^export ', '', src, flags=re.M)
block = "/* VECVIEWS START: flat views of the per-square lists (shared with the other page; keep the two copies identical) */\nconst VV = (() => {\n" + body + "\nreturn { prepare, Flat, colour, roundName };\n})();\n/* VECVIEWS END */"
for p in [os.path.join(ROOT, 'lesson-arch.html'), os.path.join(ROOT, 'tour.html')]:
    s = open(p).read()
    if '/* VECVIEWS START' in s:
        s = re.sub(r'/\* VECVIEWS START.*?/\* VECVIEWS END \*/', lambda m: block, s, flags=re.S)
    else:
        print(p, 'no markers'); continue
    open(p, 'w').write(s); print('injected', p)
