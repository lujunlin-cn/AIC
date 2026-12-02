from pathlib import Path
import hashlib, json, os
ROOT = Path(__file__).resolve().parents[1]
ADAPTER_ROOT = Path(os.environ.get('VIDEOORA_ADAPTER_ROOT', ROOT/'adapters')).resolve()
BASE_PARAMETERS = 8996674800
BUFFERS = 147538
TOTAL = 8999771458
ADAPTER_HASHES = {
    'portrait':'d18f187d630cc7854859858a827f105e278df4205960857da411d4fb22181013',
    'vertical':'c89b05dd209295543e1b07de388dd24dba6e8fabca590f859bba6475948f9b1d',
    'reference_portrait':'735ac7ecc8a79798dfe12e91b9298d2d9d9e6d5b383603f7a47d70433e368331'}

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8388608),b''):h.update(b)
    return h.hexdigest()

def audit_base(path):
    pins=json.loads((ROOT/'method/MODEL_FREEZE.json').read_text())['compact']
    for name,h in pins.items():
        if sha(Path(path)/name)!=h:raise ValueError('Base weight mismatch: '+name)
    return True

def load_bundle(path, train_arm=None):
    from compact_model import load_compact
    from peft import LoraConfig, PeftModel, get_peft_model
    m=load_compact(path)
    for p in m.parameters():p.requires_grad_(False)
    if train_arm=='a':
        modules=json.loads((ROOT/'configs/hybrid32_coverage.json').read_text())['modules']
        m=get_peft_model(m,LoraConfig(r=2,lora_alpha=4,
            rank_pattern={v['name']:v['proposed_rank'] for v in modules},
            alpha_pattern={v['name']:2*v['proposed_rank'] for v in modules},
            target_modules=[v['name'] for v in modules],lora_dropout=.05,
            bias='none',task_type='CAUSAL_LM'))
    else:
        reference=os.environ.get('VIDEOORA_REFERENCE_PORTRAIT') if train_arm=='b' else None
        a=Path(reference).resolve() if reference else ADAPTER_ROOT/'portrait'
        expected_a=ADAPTER_HASHES['reference_portrait' if reference else 'portrait']
        assert sha(a/'adapter_model.safetensors')==expected_a
        m=PeftModel.from_pretrained(m,str(a),is_trainable=False)
        if train_arm=='b':
            m.add_adapter('other_geometry',LoraConfig(r=4,lora_alpha=8,
                lora_dropout=.05,bias='none',task_type='CAUSAL_LM',
                target_modules=['q_proj','k_proj','v_proj','o_proj']))
        else:
            b=ADAPTER_ROOT/'vertical'
            assert sha(b/'adapter_model.safetensors')==ADAPTER_HASHES['vertical']
            m.load_adapter(str(b),adapter_name='other_geometry',is_trainable=False)
        m.set_adapter('other_geometry')
    for name,p in m.named_parameters():
        p.requires_grad_(bool(train_arm) and 'lora_' in name
                         and (train_arm=='a' or '.other_geometry.' in name))
    expected=8998788418 if train_arm=='a' else TOTAL
    actual=sum(p.numel() for p in m.parameters())
    buffers=sum(p.numel() for p in m.buffers())
    assert actual+buffers==expected<9000000000,(actual,buffers,expected)
    if train_arm:
        assert sum(p.numel() for p in m.parameters() if p.requires_grad)==(
            1966080 if train_arm=='a' else 983040)
        m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        m.enable_input_require_grads()
        m.config.use_cache=False
    return m
