"""Exact checks for the paper in ../paper.tex. Only the standard library is needed.

Run from this directory:
    python3 check.py walk
    python3 check.py count
No randomness. All arithmetic is in exact fractions. Long paths in the
precision test are represented by their first-step equations. In the
precision test, B, R, H, M and W stand for Phi, rho, nu, mu and W of Section 3.
"""
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, product
from math import comb, factorial, prod
import sys

def subsets(seq):
    return [u for k in range(len(seq)+1) for u in combinations(seq,k)]

def solve(A, Y=None):
    """Positive definite elimination. With no RHS, return inverse and determinant."""
    n=len(A)
    if Y is None:
        Y=[[int(i==j) for j in range(n)] for i in range(n)]
    m=[list(map(F,row+rhs)) for row,rhs in zip(A,Y)]
    d=F(1)
    for i,row in enumerate(m):
        p=row[i]
        assert p>0
        d*=p
        row[i:]=[v/p for v in row[i:]]
        for j,r in enumerate(m):
            if i!=j and r[i]:
                c=r[i]
                r[i:]=[a-c*b for a,b in zip(r[i:],row[i:])]
    return [r[n:] for r in m], d

def lap(n,edges):
    m=[[0]*n for i in range(n)]
    for i,j,l in edges:
        assert i!=j
        for u,v in [(i,j),(j,i)]:
            m[u][u]+=F(1,l)
            m[u][v]-=F(1,l)
    return m

def minor(m,I):
    return [[m[i][j] for j in I] for i in I]

def graph(n,edges):
    g=[set() for i in range(n)]
    for u,v in edges:
        assert u!=v and v not in g[u]
        g[u].add(v)
        g[v].add(u)
    return g

def connected(g):
    seen={0}
    for _ in g:
        seen.update(set().union(*(g[i] for i in seen)))
    return len(seen)==len(g)

def visited_dp(g):
    """Direct cover time. Solve each visited-set block exactly."""
    n=len(g)
    @lru_cache(None)
    def block(S):
        if len(S)==n:
            return dict.fromkeys(S,F(0))
        I=sorted(S)
        A=[[len(g[i]) if i==j else -int(j in g[i]) for j in I] for i in I]
        Y=[[len(g[i])+sum(block(S|{v})[v] for v in g[i]-S)] for i in I]
        sol,_=solve(A,Y)
        return {v:r[0] for v,r in zip(I,sol)}
    ans=block(frozenset({0}))[0]
    block.cache_clear()
    return ans

def attach(n,edges,marks,a,b):
    e=list(edges)
    for v in [0]+list(marks):
        for _ in range(a*b if v==0 else a):
            e.append((v,n))
            v=n
            n+=1
    g=graph(n,e)
    assert connected(g) and max(map(len,g))<=3
    return g

def scaled(L,marks,a,b,extra):
    """Solve the grounded core equations directly without the pole formula."""
    n=len(L)
    tip=[0]+list(marks)
    ans=F(0)
    for U in subsets(extra):
        I=[i for i in range(n) if i not in U]
        for T in subsets(tip):
            if not T and not U:
                continue
            A=minor(L,I)
            B=[]
            for j,i in enumerate(I):
                length=a*(b if i==0 else 1)
                if i in T:
                    A[j][j]+=F(1,length)
                B.append([L[i][i]+(2-int(i in T))*length*int(i in tip)])
            ans+=(-1)**(len(T)+len(U)+1)*solve(A,B)[0][0][0]
    return ans/a**2

def polynomial(xs,ys):
    """Newton interpolation in increasing monomial order."""
    c=list(map(F,ys))
    assert len(xs)==len(c)
    for k in range(1,len(c)):
        for i in range(len(c)-1,k-1,-1):
            c[i]=(c[i]-c[i-1])/(xs[i]-xs[i-k])
    a=[c[-1]]
    for i in range(len(c)-2,-1,-1):
        a=[x-xs[i]*y for x,y in zip([c[i]]+a,a+[0])]
    return a

def evaluate(p,x):
    a=0
    for c in reversed(p):
        a=x*a+c
    return a

def direct_test():
    assert visited_dp([set()])==0 and visited_dp(graph(2,[(0,1)]))==1
    assert visited_dp(graph(3,[(0,1),(0,2)]))==5
    print('direct DP singleton, edge, path of length 2 from middle:',0,1,5)
    total=cores=gap=0
    counts={}
    for n in [3,4]:
        for e in subsets(list(combinations(range(n),2))):
            g=graph(n,e)
            if not connected(g) or max(len(g[i]) for i in range(3))>2:
                continue
            L=lap(n,[(i,j,1) for i,j in e])
            for q in range(2,n):
                if q==3 and len(g[3])>2:
                    continue
                marks=list(range(1,q+1))
                cores+=1
                counts[n,q]=counts.get((n,q),0)+1
                for a,b in [(1,1),(1,2),(2,1),(2,2)]:
                    ans=visited_dp(attach(n,e,marks,a,b))
                    via_ie=scaled(L,marks,a,b,range(1,n))*a*a
                    tips=scaled(L,marks,a,b,[])*a*a
                    assert ans==via_ie and tips<=ans,(e,ans,via_ie)
                    if ans!=tips:
                        if not gap:
                            print('extra core vertex witness',e,'marks',marks,'a,b',a,b,
                                  'full',ans,'tips',tips)
                        gap+=1
                    total+=1
    print('valid labeled cores by (N,q)',counts,'total',cores,
          'DP vs full inclusion-exclusion',total,'strict tip gaps',gap)
    assert gap>0

def precision_test():
    # The triangle is attached by a bridge. Vertex 4 is an unmarked leaf.
    e=[(0,1),(1,2),(2,3),(1,3),(0,4)]
    N,q,marks=5,2,[2,3]
    L=lap(N,[(i,j,1) for i,j in e])
    G,det=solve(minor(L,range(1,N)))
    assert det==3
    print('precision core',e,'marks',marks,'det A',det)
    for a,b in [(1,1),(2,2)]:
        v=visited_dp(attach(N,e,marks,a,b))
        assert v==a*a*scaled(L,marks,a,b,[4])
        print('precision core DP a,b',a,b,'full',v)
    ys=[]
    coeff=[]
    evaluations=0
    for b in range(1,4+q*(q+1)):
        E=int(det)**q*prod((i*(b*i+1))**(q+1) for i in range(1,q+1))
        R=16*N**3
        B=2**(2*N+1)*100*b*b*N**4
        H=2*q+(16*B*E-1).bit_length()
        M=(16*R*H**2)**2
        W=H*(2*H**2)**H*M**q
        bits=(8*W*E).bit_length()
        h=[F(0)]*(q+1)
        for i in range(1,H+1):
            a=M*i
            # Hitting every tip forces vertices 0,1,2,3, leaving 4 as the only extra.
            C=scaled(L,marks,a,b,[4])*a*a
            evaluations+=1
            approx=F(-((-C.numerator<<bits)//C.denominator),1<<bits)
            assert C<=approx<=C+F(1,8*W*E)
            # Lagrange basis at 0 multiplied by product (1-M*d*x), d!=i.
            weights=[F((-1)**(H-i)*i**(H-1),factorial(i-1)*factorial(H-i)),F(0),F(0)]
            for d in range(1,H+1):
                if d!=i:
                    for j in (2,1):
                        weights[j]-=M*d*weights[j-1]
            for j in range(q+1):
                h[j]+=approx*weights[j]/(a*a)
        rounded=[F(round(v*E),E) for v in h]
        assert all(abs(w-v)*E<F(3,8) for w,v in zip(rounded,h))
        coeff.append(rounded)
        ys.append(F(1,b))
        print('probe b=%d H=%d M=%d bits=%d coefficients'%(b,H,M,bits),*rounded)
    print('implicit path evaluations',evaluations)
    for j in range(q+1):
        values=[y*y*prod((y+i)**(j+1) for i in range(1,q+1))*v[j] for y,v in zip(ys,coeff)]
        p=polynomial(ys,values)
        assert all(c==0 for c in p[3+q*(j+1):])
        for k in range(1,q+1):
            normal=(-1)**k*(2*q-k-F(1,k))*k*k*prod((i-k)**(j+1) for i in range(1,q+1) if i!=k)
            actual=evaluate(p,-k)/normal
            direct=sum(sum(G[i-1][v-1] for i in S for v in S)**j for S in combinations(marks,k))
            assert actual==direct
            print('moment k,j',k,j,'recovered = direct',actual)

def beyond_order():
    # First terms in the signed U={4} sum on the precision core, b=1.
    L=lap(5,[(0,1,1),(1,2,1),(2,3,1),(1,3,1),(0,4,1)])
    R,_=solve(minor(L,range(4)))
    ans=[F(0)]*4
    for T in subsets([0,2,3]):
        vec=[F(0)]*4
        for j in [1,2,3]:
            rhs=[(int(i in [0,2,3])*(2-int(i in T)) if j==1 else
                  L[i][i] if j==2 else 0)-int(i in T)*vec[i] for i in range(4)]
            vec=[sum(a*b for a,b in zip(row,rhs)) for row in R]
            ans[j]+=(-1)**len(T)*vec[0]
    assert ans[:3]==[0,0,0] and ans[3]>0
    print('full minus tips only, scaled x coefficients 0 through 3 at b=1:',*ans)
    assert 2*1-1-F(1,1)==0
    print('q=k=1 normalization',0)

def walk_checks():
    print('command: python3 check.py walk')
    print('seed: none, deterministic exact fractions; Python',sys.version.split()[0])
    direct_test()
    beyond_order()
    precision_test()
    print('walk checks PASS')

if __name__=='__main__' and sys.argv[1:]==['walk']:
    walk_checks()

def site_network(n,e,r):
    """Ground is auxiliary vertex n and site zero. Each incidence has its own site."""
    q=n+len(e)+2
    chains=[[] for _ in range(n+1)]
    chains[n].append(0)
    aux=graph(n,e)
    ext=[(i,n,1) for i in range(n)]+[(i,j,r) for i,j in e]
    ext.extend((i,n,r) for i in range(n) for _ in range(n-len(aux[i])))
    fixed=[]
    u=0
    for i,j,l in ext:
        chains[i].append(u+1)
        chains[j].append(u+2)
        fixed.append((u+1,u+2,l))
        u+=2
    marks=[]
    for i in list(range(n))+[n]*(q-n):
        u+=1
        chains[i].append(u)
        marks.append(u)
    links=[(a,b) for c in chains for a,b in zip(c,c[1:])]
    return u,marks,fixed,links

def raw_moments(A,marks,kmax,jmax):
    inv,det=solve(A)
    v=[[F(0) for j in range(jmax+1)] for k in range(kmax+1)]
    for k in range(kmax+1):
        for T in combinations(marks,k):
            val=sum((inv[i-1][j-1] for i in T for j in T),F(0))
            for j in range(jmax+1):
                v[k][j]+=val**j
    return det,v

def contracted(n,e,r,J):
    u,marks,fixed,links=site_network(n,e,r)
    q=len(marks)
    xs=list(range(1,u*J+2))
    data=[]
    for t in xs:
        site_edges=fixed+[(a,b,t) for a,b in links]
        L=lap(u+1,site_edges)
        delta,v=raw_moments(minor(L,range(1,u+1)),marks,n,J)
        data.append((delta*t**u,v))
        if t<=2:
            # Realize ordinary unit edges at t=1,2 as a separate check.
            seq=[]
            size=u+1
            for a,b,l in site_edges:
                for _ in range(l-1):
                    seq.append((a,size))
                    a=size
                    size+=1
                seq.append((a,b))
            aug=attach(size,seq,marks,1,1)
            assert max(map(len,aug))==3
            full=lap(size,[(i,j,1) for i,j in seq])
            assert raw_moments(minor(full,range(1,size)),marks,n,J)[1]==v
    ans=[[F(0)]*(J+1) for k in range(n+1)]
    orders=[]
    for j in range(J+1):
        vals=[p**j for p,v in data]
        den=polynomial(xs,vals)
        h=next(i for i,d in enumerate(den) if d)
        orders.append(h)
        for k in range(n+1):
            num=polynomial(xs,[p**j*v[k][j] for p,v in data])
            assert all(c==0 for c in num[:h])
            ans[k][j]=num[h]/den[h]-sum(comb(q-n,k-i)*ans[i][j] for i in range(k))
    print('site interpolation n=%d m=%d q=%d r=%d dimension=%d nodes=%d orders='%
          (n,len(e),q,r,u,len(xs)),orders,'unit expansions t=1,2 agree')
    return ans

def ordinary(n,e,r,J):
    G=graph(n,e)
    A=[[F(int(i==j))+F(n if i==j else -int(j in G[i]),r) for j in range(n)] for i in range(n)]
    return raw_moments(A,range(1,n+1),n,J)

def independent(n,e,use_sites=False):
    m=len(e)
    xs=[F(1,r) for r in range(1,n*m+2)]
    vals=[]
    for z in xs:
        r=z.denominator
        det,mom=ordinary(n,e,r,m)
        if use_sites:
            via=contracted(n,e,r,m)
            assert via==mom
            mom=via
        vals.append((det,mom))
    counts=[]
    # Directly interpolate det(B_z)^l times the centered moment.
    # Its lower coefficients vanish, and the determinant at 0 equals 1.
    for k in range(n+1):
        moments=[]
        for l in range(m+1):
            sample=[p**l*sum(comb(l,j)*(-k)**(l-j)*v[k][j] for j in range(l+1)) for p,v in vals]
            poly=polynomial(xs,sample)
            assert all(c==0 for c in poly[:l]) and all(c==0 for c in poly[n*l+1:])
            moments.append(poly[l])
        selection=[F(1)]
        for i in range(1,m+1):
            selection=[(1-F(n*k,2*i))*a-F(1,2*i)*b for a,b in zip(selection+[0],[0]+selection)]
        count=sum(x*y for x,y in zip(selection,moments))
        brute=sum(all(i not in T or j not in T for i,j in e) for T in combinations(range(n),k))
        assert count==brute
        counts.append(int(count))
    return counts

def constraints():
    # All functions of two input bits with distinct or repeated gate inputs.
    # Add a freely chosen third bit and also test a constant gate by its table.
    hist=[0]*9
    for f in range(16):
        for b in [0,1]:
            contexts=[{0:x,b:y,3:(f>>(2*x+y))&1} for x,y in product(range(2),repeat=2)
                      if b!=0 or x==y]
            groups=[contexts,[{3:1}]]+[[{i:0},{i:1}] for i in range(3)]
            vertices=[]
            e=[]
            for c,group in enumerate(groups):
                for v in group:
                    for j,(cc,w) in enumerate(vertices):
                        if c==cc or any(v[i]!=w[i] for i in v.keys() & w.keys()):
                            e.append((j,len(vertices)))
                    vertices.append((c,v))
            got=sum(all(i not in T or j not in T for i,j in e)
                    for T in combinations(range(len(vertices)),len(groups)))
            want=sum((f>>(2*s[0]+s[b]))&1 for s in product(range(2),repeat=3))
            assert want==got
            hist[got]+=1
    print('truth tables 16 x 2 input identifications, 3 input bits, histogram by satisfying counts 0..8',hist)

def count_checks():
    print('command: python3 check.py count')
    print('seed: none, deterministic exact fractions; Python',sys.version.split()[0])
    for n,e,r,J in [(1,[],1,2),(2,[(0,1)],2,2),(3,[(0,1),(1,2)],1,2)]:
        got=contracted(n,e,r,J)
        assert got==ordinary(n,e,r,J)[1]
        print('edges',e,'ordinary moments k=0..n by row, j=0..2',[[str(c) for c in row] for row in got])
    print('edge graph independent counts through both interpolations',independent(2,[(0,1)],True))
    for n in range(1,5):
        total=0
        by_k=[0]*(n+1)
        for e in subsets(list(combinations(range(n),2))):
            got=independent(n,e)
            by_k=[v+w for v,w in zip(by_k,got)]
            total+=1
        assert by_k==[comb(n,k)*2**(comb(n,2)-comb(k,2)) for k in range(n+1)]
        print('n',n,'labeled graphs',total,'independent sets across graphs by size',by_k)
    constraints()
    print('count checks PASS')

if __name__=='__main__':
    if sys.argv[1:]==['count']:
        count_checks()
    elif sys.argv[1:]!=['walk']:
        raise SystemExit('choose walk or count')
