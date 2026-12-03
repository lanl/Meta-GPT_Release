"""Check exported pilot strings against the original vocabulary/parser without FDTD."""
from pathlib import Path
import ast, csv, json, re, sys
import torch

P=Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root (config.py)
import config as C
# Extract unchanged tokenizer and geometry-parser definitions without importing
# the original module's unrelated Lightning and Lumerical dependencies.
notebooks=C.SRC_METAGPT
namespace={'re':re}
for filename,names in [('MetaGPT.py',{'build_trie','MetaGPTTokenizer'}),('EvalMetasurface.py',{'parse_geometry_string_v2'})]:
    file=notebooks/filename
    tree=ast.parse(file.read_text(encoding='utf8'))
    definitions=[x for x in tree.body if isinstance(x,(ast.FunctionDef,ast.ClassDef)) and x.name in names]
    exec(compile(ast.Module(body=definitions,type_ignores=[]),str(file),'exec'),namespace)
MetaGPTTokenizer=namespace['MetaGPTTokenizer']
parse_geometry_string_v2=namespace['parse_geometry_string_v2']

vocab=torch.load(C.VOCAB,map_location='cpu',weights_only=False)
tokenizer=MetaGPTTokenizer(vocab)
input_name=sys.argv[1] if len(sys.argv)>1 else 'pilot_fdtd_inputs.csv'
if Path(input_name).name != input_name: raise ValueError('Input must be a file in the revision directory')
rows=list(csv.DictReader((P/input_name).open(encoding='utf8',newline='')))
failures=[]
for row in rows:
    s=row['metastring']
    try:
        ids=tokenizer.encode(s)
        if ''.join(tokenizer.int_to_str[i] for i in ids)!=s: raise ValueError('tokenizer round-trip mismatch')
        shapes,dims=parse_geometry_string_v2(s)
        grid=s.split('|')[-1].removesuffix('<end>')
        expected=sum(len(x.split('_')) for x in grid.split(';'))
        if len(shapes)!=expected or len(dims)!=expected: raise ValueError('geometry parser omitted cells')
    except (ValueError,IndexError,KeyError) as exc:
        failures.append({'simulation_id':row['simulation_id'],'error':str(exc)})
report={'inputs':len(rows),'passed':len(rows)-len(failures),'failed':len(failures),'failure_details':failures,'scope':'Tokenization round-trip and geometry-cell parsing only; no FDTD connection, material assignment, geometry build, mesh or solver validation.'}
(P/(Path(input_name).stem+'_parser_check.json')).write_text(json.dumps(report,indent=2),encoding='utf8')
print(json.dumps(report,indent=2))
