// Triangle distances and interval bounds for check_surface_gap.py.
// Positions and distances are in metres. No simulation code is linked.
#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {
using std::min;
using std::max;
constexpr double tol = 1e-10;
constexpr double goal = 0.0005;  // seek a useful positive bound when inexpensive
struct V {
    double x, y, z;
    V operator+(V b) const { return {x+b.x, y+b.y, z+b.z}; }
    V operator-(V b) const { return {x-b.x, y-b.y, z-b.z}; }
    V operator*(double f) const { return {x*f, y*f, z*f}; }
    double at(int i) const { return i==0 ? x : i==1 ? y : z; }
};
double dot(V a, V b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
V cross(V a, V b) { return {a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x}; }
double sq(V a) { return dot(a,a); }
double clip(double v) { return std::clamp(v,0.,1.); }
using Tri = std::array<V,3>;
Tri mid(const Tri &a, const Tri &b) {
    return {(a[0]+b[0])*.5,(a[1]+b[1])*.5,(a[2]+b[2])*.5};
}
struct Box {
    V lo{1e30,1e30,1e30}, hi{-1e30,-1e30,-1e30};
    void add(V p) {
        lo.x=min(lo.x,p.x);lo.y=min(lo.y,p.y);lo.z=min(lo.z,p.z);
        hi.x=max(hi.x,p.x);hi.y=max(hi.y,p.y);hi.z=max(hi.z,p.z);
    }
    double gap2(const Box &b) const {
        V d{max(0.,max(lo.x-b.hi.x,b.lo.x-hi.x)),
            max(0.,max(lo.y-b.hi.y,b.lo.y-hi.y)),
            max(0.,max(lo.z-b.hi.z,b.lo.z-hi.z))};
        return sq(d);
    }
};
Box box(const Tri &a, const Tri &b) {
    Box r;for(V p:a)r.add(p);for(V p:b)r.add(p);return r;
}
double pointEdge(V p,V a,V b) {
    V d=b-a;return sq(p-a-d*clip(dot(p-a,d)/max(1e-100,sq(d))));
}
// Include all four endpoint projections and the stationary interior pair.
double edgeEdge(V a,V b,V c,V d) {
    V u=b-a,v=d-c,w=c-a,n=cross(u,v);
    double den=sq(n);
    if(den>1e-60) {
        double s=dot(cross(w,v),n),t=dot(cross(w,u),n);
        if(s>=0 && t>=0 && s<=den && t<=den) {
            double h=dot(w,n);return h*h/den;
        }
    }
    return min(min(pointEdge(a,c,d),pointEdge(b,c,d)),
               min(pointEdge(c,a,b),pointEdge(d,a,b)));
}
struct Plane {
    V a,u,v,n;
    double den;
    explicit Plane(const Tri &f):a(f[0]),u(f[1]-a),v(f[2]-a),n(cross(u,v)),den(sq(n)) {}
    bool projectsInside(V p) const {
        double x=dot(cross(p-a,v),n),y=dot(cross(u,p-a),n);
        return den>1e-60 && x>=0 && y>=0 && x+y<=den;
    }
    double test(const Tri &t, double best) const {
        double h[3];
        for(int i=0;i<3;i++) {
            h[i]=dot(t[i]-a,n);
            if(h[i]*h[i]<best*den && projectsInside(t[i]))best=h[i]*h[i]/den;
        }
        // A transversal edge through a triangle can have positive endpoint
        // and edge distances. Check these intersections explicitly.
        for(int i=0;i<3;i++) {
            int j=(i+1)%3;
            if(h[i]*h[j]<0 && projectsInside(t[i]+(t[j]-t[i])*(h[i]/(h[i]-h[j]))))
                return 0.;
        }
        return best;
    }
};
double distance(const Tri &a,const Tri &b) {
    double best=Plane(a).test(b,1e60);
    if(best==0.)return 0.;
    best=Plane(b).test(a,best);
    if(best==0.)return 0.;
    for(int i=0;i<3;i++)for(int j=0;j<3;j++)
        best=min(best,edgeEdge(a[i],a[(i+1)%3],b[j],b[(j+1)%3]));
    return std::sqrt(best);
}

struct Result {
    double nearest=1e30, lower=1e30, at=-1.;
    int a=-1,b=-1, sa=-1,sb=-1,status=0,depth=0;
    void flag(int code,int i,int j,double u) {
        if(code>status){status=code;sa=i;sb=j;at=u;}
        lower=0.;
    }
};
// The distance between moving triangles is Lipschitz with constant bounded
// by the largest relative displacement of any vertex pair over this substep.
// A midpoint gap exceeding half this bound certifies the entire substep.
void sweep(const Tri &a,const Tri &b,const Tri &c,const Tri &d,
           int i,int j,int depth,int limit,double u,double span,Result &r) {
    if(r.status==2)return;
    r.depth=max(r.depth,depth);
    double bound=std::sqrt(box(a,b).gap2(box(c,d)));
    if(bound>goal || (bound>tol && depth>=min(6,limit))){r.lower=min(r.lower,bound);return;}
    Tri p=mid(a,b),q=mid(c,d);
    double gap=distance(p,q);
    if(gap<=tol){r.flag(2,i,j,u+span*.5);return;}
    double v2=0.;
    for(int k=0;k<3;k++)for(int l=0;l<3;l++)
        v2=max(v2,sq((b[k]-a[k])-(d[l]-c[l])));
    bound=gap-.5*std::sqrt(v2);
    if(bound>goal || (bound>tol && depth>=min(6,limit))){r.lower=min(r.lower,bound);return;}
    if(depth>=limit){r.flag(1,i,j,u+span*.5);return;}
    sweep(a,p,c,q,i,j,depth+1,limit,u,span*.5,r);
    sweep(p,b,q,d,i,j,depth+1,limit,u+span*.5,span*.5,r);
}

struct Face {
    Tri start,end;
    Box fixed,span;
    Face(const double *a,const double *b,const int *ids) {
        for(int k=0;k<3;k++) {
            int n=ids[k]*3;
            start[k]={a[n],a[n+1],a[n+2]};
            end[k]={b[n],b[n+1],b[n+2]};
        }
        fixed=box(start,start);span=box(start,end);
    }
};
struct Node {
    Box fixed,span;
    int first,last,left=-1,right=-1;
};
struct Tree {
    std::vector<Node> nodes;
    std::vector<int> order;
    std::vector<Face> faces;
    int build(int first,int last) {
        int at=nodes.size();Node n;
        n.first=first;n.last=last;
        for(int k=first;k<last;k++) {
            auto &f=faces[order[k]];
            n.fixed.add(f.fixed.lo);n.fixed.add(f.fixed.hi);
            n.span.add(f.span.lo);n.span.add(f.span.hi);
        }
        nodes.push_back(n);
        if(last-first>6) {
            V v=n.span.hi-n.span.lo;
            int axis=v.x>v.y?0:1;if(v.z>v.at(axis))axis=2;
            int pivot=(first+last)/2;
            auto coord=[&](int i){auto &s=faces[i].span;return s.lo.at(axis)+s.hi.at(axis);};
            std::nth_element(order.begin()+first,order.begin()+pivot,order.begin()+last,
                             [&](int i,int j){return coord(i)<coord(j);});
            nodes[at].left=build(first,pivot);
            nodes[at].right=build(pivot,last);
        }
        return at;
    }
    void query(int index,const Face &f,int i,Result &r,int limit) const {
        const Node &n=nodes[index];
        double span2=f.span.gap2(n.span);
        if(span2>goal*goal && f.fixed.gap2(n.fixed)>=r.nearest*r.nearest) {
            r.lower=min(r.lower,std::sqrt(span2));return;
        }
        if(n.left>=0) {
            query(n.left,f,i,r,limit);query(n.right,f,i,r,limit);return;
        }
        for(int k=n.first;k<n.last;k++) {
            int j=order[k];auto &g=faces[j];
            if(f.fixed.gap2(g.fixed)<r.nearest*r.nearest) {
                double gap=distance(f.start,g.start);
                if(gap<r.nearest){r.nearest=gap;r.a=i;r.b=j;}
                if(gap<=tol)r.flag(2,i,j,0.);
            }
            if(r.status!=2)sweep(f.start,f.end,g.start,g.end,i,j,0,limit,0.,1.,r);
        }
    }
};
} // namespace

extern "C" void audit(const double *x,int nx,const int *fx,int mx,
                      const double *y,int ny,const int *fy,int my,
                      int frames,int limit,int jobs,double *out) {
#ifdef _OPENMP
    omp_set_num_threads(jobs);
#pragma omp parallel for schedule(dynamic,1)
#endif
    for(int frame=0;frame<frames;frame++) {
        int next=min(frames-1,frame+1);
        Tree tree;tree.faces.reserve(my);tree.nodes.reserve(my*2);
        for(int j=0;j<my;j++)tree.faces.emplace_back(y+frame*ny*3,y+next*ny*3,fy+3*j);
        tree.order.resize(my);std::iota(tree.order.begin(),tree.order.end(),0);
        tree.build(0,my);
        Result r;
        for(int i=0;i<mx;i++) {
            Face face(x+frame*nx*3,x+next*nx*3,fx+3*i);
            tree.query(0,face,i,r,limit);
        }
        double *p=out+frame*9;
        p[0]=r.nearest;p[1]=r.a;p[2]=r.b;p[3]=r.status;p[4]=r.lower;
        p[5]=r.sa;p[6]=r.sb;p[7]=r.at;p[8]=r.depth;
    }
}
