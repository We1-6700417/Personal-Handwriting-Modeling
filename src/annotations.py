import sqlite3, json
from pathlib import Path

def connect():
    db=sqlite3.connect('data/annotations.sqlite')
    db.row_factory=sqlite3.Row
    db.executescript("""
    CREATE TABLE IF NOT EXISTS samples(
      sample_id TEXT PRIMARY KEY, course_id TEXT NOT NULL,page_id TEXT NOT NULL,
      image_path TEXT NOT NULL, character_label TEXT, character_type TEXT,
      bounding_box TEXT NOT NULL,annotation_status TEXT CHECK(annotation_status IN ('pending','verified','rejected')),
      preprocessing_version TEXT, reviewer TEXT, sha256 TEXT,
      CHECK(annotation_status!='verified' OR (length(coalesce(character_label,''))>0 AND reviewer!='algorithm')));
    CREATE VIEW IF NOT EXISTS confirmed AS SELECT * FROM samples WHERE annotation_status='verified';
    CREATE TABLE IF NOT EXISTS masks(sample_id TEXT PRIMARY KEY,bits TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS history(at_time TEXT, old_row TEXT);
    """)
    return db

def character_type(label):
    return ('unknown' if not label else 'digit' if label.isdigit() else 'han' if '一'<=label<='鿿'
            else 'greek' if 'Α'<=label<='ω' else 'latin' if label.isalpha() else 'symbol')


def put(db,page,sid,box,label='',status='pending',reviewer='algorithm'):
    x,y,X,Y=box
    if not (0<=x<X<=page['width'] and 0<=y<Y<=page['height']):
        raise ValueError(box)
    if len(label)>1 or (status=='verified' and (not label or reviewer=='algorithm')):
        raise ValueError(label)
    kind=character_type(label)
    old=db.execute('SELECT * FROM samples WHERE sample_id=?',(sid,)).fetchone()
    if old:
        if reviewer=='algorithm': return
        if old['page_id']!=page['page_id']: raise ValueError(sid)
        if old['bounding_box']!=json.dumps(box):
            db.execute('delete from masks where sample_id=?',(sid,))
        db.execute('INSERT INTO history VALUES(current_timestamp,?)',(json.dumps(dict(old)),))
    db.execute('INSERT OR REPLACE INTO samples VALUES(?,?,?,?,?,?,?,?,?,?,?)',
        (sid,page['course_id'],page['page_id'],page['image_path'],label,kind,json.dumps(box),status,'1.0',reviewer,page['sha256']))
