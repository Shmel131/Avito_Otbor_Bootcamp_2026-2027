// One immutable event index shared by all markets. Only rows with time < T
// are consumed by buyer_stats, including when a listing has moved.
struct BuyerIndex {
    vector<Action> rows;
    BuyerIndex(Matrix a) {
        if (a.ndim()!=2 || a.shape(1)!=5) throw invalid_argument("expected full history");
        py::gil_scoped_release release;
        rows.reserve(a.shape(0));
        for (int64_t i=0;i<a.shape(0);++i) {
            auto p=a.data(i);
            rows.push_back({p[0],p[1],p[3],p[4],p[2]});
        }
        sort(rows.begin(),rows.end(),[](const Action &a,const Action &b){
            return tie(a.user,a.item,a.t,a.kind)<tie(b.user,b.item,b.t,b.kind);
        });
    }
};
struct BuyerStats {
    struct Area {int n=0, likes=0, sent=0, recent=0, last=-NEVER;};
    unordered_map<int,Area> geo;
    int unique=0, sent=0, likes=0, recent=0, liked_sent=0, repeat=0,
        delayed=0, direct=0, last=-NEVER, last_msg=-NEVER, top=0, max_sent=0;
    void compute(const BuyerIndex *index,int buyer,int cut) {
        if(!index) return;
        const auto &a=index->rows;
        auto r=lower_bound(a.begin(),a.end(),buyer,[](auto &v,int id){return v.user<id;});
        while(r!=a.end() && r->user==buyer){
            int id=r->item, start=NEVER, end=-NEVER, views=0, loc=0, msg=-NEVER, fav=-NEVER;
            while(r!=a.end() && r->user==buyer && r->item==id){
                const auto &e=*r++;
                int t=e.t-cut;
                if(t>=0) continue;
                loc=e.loc;
                start=min(start,t);end=t;
                if(e.kind==VIEW) views++;
                if(e.kind==MSG) msg=t;
                if(e.kind==FAV) fav=t;
            }
            if(start==NEVER) continue;
            auto &g=geo[loc];
            unique++;
            top=max(top,++g.n);
            if(msg!=-NEVER) {
                sent++;max_sent=max(max_sent,++g.sent);
                delayed+=msg-start>=1800;
                direct+=msg-start<90;
                liked_sent+=fav!=-NEVER && fav<=msg;
            }
            if(fav!=-NEVER){ ++likes; ++g.likes; }
            if(end>=-6*H){ ++recent; ++g.recent; }
            repeat+=views>1;
            g.last=max(g.last,end);
            last=max(last,end);last_msg=max(last_msg,msg);
        }
    }
    void append(vector<float> &out,int loc,int local_n,int t) const {
        auto it=geo.find(loc);
        Area a=it==geo.end()?Area{}:it->second;
        float x[]={float(unique),float(sent),float(likes),float(recent),float(geo.size()),
            hours(last_msg),float(local_n)/(unique+1.f),float(last>t),
            liked_sent/(sent+2.f),liked_sent/(likes+2.f),delayed/(sent+2.f),
            direct/(sent+2.f),repeat/(unique+2.f),sent/(unique+2.f),
            float(a.n),float(a.likes),float(a.sent),float(a.recent),hours(a.last),
            a.n/(unique+1.f),a.n/(top+1.f),a.sent/(max_sent+1.f),
            a.recent/(recent+1.f),float(a.n>0&&a.n==top)};
        out.insert(out.end(),begin(x),end(x));
    }
};
