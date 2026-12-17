import re
from decimal import Decimal
def clean(v):
    s=str(v).strip().casefold().rstrip('*').strip()
    s=re.sub(r'\s*g\s*\(w/batt\.\)$','',s)
    if re.fullmatch(r'[+-]?(?:\d+|\d{1,3}(?:,\d{3})+)?(?:\.\d+)?',s) and re.search('[0-9]',s):
        return Decimal(s.replace(',',''))
    return s
def execute(rows,tool,args):
    col=args['column']
    if type(col)!=int or not 1<=col<=len(rows[0]):raise ValueError('column')
    if tool=='lookup':
        i=args['row']
        if set(args)!={'row','column'} or type(i)!=int or not 1<=i<=len(rows):raise ValueError('row')
        return [i],rows[i-1][col-1]
    if tool!='filter' or set(args)!={'column','op','value'}:raise ValueError('schema')
    op=args['op'];v=clean(args['value'])
    if op not in ('gt','lt','ge','le','eq') or type(args['value']) not in (str,int,float):raise ValueError('op or value')
    if op!='eq' and not isinstance(v,Decimal):raise ValueError('threshold')
    hits=[]
    for i,r in enumerate(rows,1):
        x=clean(r[col-1])
        if x=='' or type(x)!=type(v):continue
        if {'eq':x==v,'lt':x<v,'gt':x>v,'le':x<=v,'ge':x>=v}[op]:hits.append(i)
    return hits,str(len(hits))
