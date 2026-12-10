"""Rewrite a .pptx without ZIP folder entries.

pptxgenjs writes a directory entry for every folder.  PowerPoint opens such a
file, but cloud editors -- Canva and Google Slides among them -- have been
known to refuse it, so strip them before handing the deck over.
"""
import os
import sys
import zipfile

for path in sys.argv[1:]:
    tmp = path + ".tmp"
    with zipfile.ZipFile(path) as zi:
        names = [n for n in zi.namelist() if not n.endswith("/")]
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zo:
            for n in names:
                zo.writestr(zi.getinfo(n), zi.read(n))
    os.replace(tmp, path)
    print("%s: %d entries, no folders" % (path, len(names)))
