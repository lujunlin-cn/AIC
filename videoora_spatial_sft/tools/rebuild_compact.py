"""Rebuild the compact checkpoint from the pinned original; no model is run."""
import argparse,hashlib,json,mmap,os,shutil,struct
from pathlib import Path
from vocabulary import select
p=argparse.ArgumentParser();p.add_argument('--original',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
N=Path(__file__).resolve().parent
manifest=json.loads((N/'MODEL_FREEZE.json').read_text())
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
assert not a.out.exists(),'output must be a new directory'
for n,h in manifest['original'].items():assert sha(a.original/n)==h,n
ids,_=select(a.original/'tokenizer.json');a.out.mkdir(parents=True)
source=a.original/'model-00001-of-00008.safetensors';dest=a.out/source.name
header=json.dumps({'__metadata__':{'format':'pt'},'lm_head.weight':{'dtype':'BF16','shape':[len(ids),4096],'data_offsets':[0,len(ids)*8192]}},separators=(',',':')).encode();header+=b' '*((-len(header))%8)
with source.open('rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as mm,dest.open('xb') as out:
 n=struct.unpack('<Q',mm[:8])[0];h=json.loads(mm[8:8+n]);assert h['lm_head.weight']['shape']==[248320,4096]
 base=8+n+h['lm_head.weight']['data_offsets'][0];out.write(struct.pack('<Q',len(header)));out.write(header)
 for token in ids:out.write(mm[base+token*8192:base+(token+1)*8192])
 out.flush();os.fsync(out.fileno())
assert sha(dest)==manifest['compact'][source.name]
for n in manifest['compact']:
 if n!=source.name:(a.out/n).symlink_to((a.original/n).resolve())
for source in a.original.iterdir():
 if source.is_file() and source.suffix!='.safetensors':shutil.copy2(source,a.out/source.name)
config=json.loads((a.original/'config.json').read_text());config.update(compact_output_rows=len(ids),compact_output_token_ids=ids,architectures=['CompactQwen3_5ForConditionalGeneration'])
(a.out/'config.json').write_text(json.dumps(config,indent=2)+'\n')
index=json.loads((a.out/'model.safetensors.index.json').read_text());index['metadata']['total_size']=8996674800*2
(a.out/'model.safetensors.index.json').write_text(json.dumps(index,indent=2)+'\n')
print('COMPACT_CHECKPOINT_CREATED',a.out)
