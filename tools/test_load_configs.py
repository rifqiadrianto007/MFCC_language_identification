from datasets import load_dataset
cfgs = ['es-ES','es','id-ID','id']
for cfg in cfgs:
    try:
        ds = load_dataset('PolyAI/minds14', cfg, split='train[:1]')
        print('OK', cfg, '->', ds.num_rows)
    except Exception as e:
        print('ERR', cfg, '->', type(e).__name__, str(e).splitlines()[0])
