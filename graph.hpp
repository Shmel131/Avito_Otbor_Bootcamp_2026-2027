// Included from engine.cpp after the market definitions. Each path is local
// to a market and a cutoff. The only input from the query is its prefix.
constexpr int STEPS = 10;
struct Link {
    float visits = 0, intent = 0, close = 0, next = 0;
};
struct Paths {
    Link edges[STEPS]{};
    float near = 0, long_mass = 0, after = 0, activated = 0, from_contact = 0;
    float votes = 0, messages = 0, peer_favs = 0, peak = 0, similarity = 0, lift = 0;
    float second = 0, second_msg = 0, best_second = 0, mixed = 0, affinity = 0;
    int witnesses = 0, sources = 0, related = 0;
};
const vector<string> graph_scalars = {
    "source_count","witnesses","graph_votes","graph_msgs","graph_favs","graph_peak",
    "graph_cvr","graph_cos","graph_lift","graph_close","graph_long","graph_after",
    "graph_activated","graph_contact","graph_second","graph_second_msg","graph_second_max",
    "graph_second_sources","graph_score","graph_extra","fast_repeat","fav_cvr",
    "user_return","age_vs_anchor","arrived_after_anchor","msg_velocity","u_velocity",
    "u_today","u_yesterday","m_today","m_yesterday","likes_before_msg","wide_users",
    "narrow_users","rare_buyers","unique_buyers","user_msg_rate","user_fav_rate",
    "user_session","short_visit","pref_count","pref_last","pref_repeat","share_recent",
    "max_seen_views","dwell_ratio","age_in_session","last_intent","contact_age",
    "local_share","local_strength","rank_votes","rank_msg","rank_second","rank_trend",
    "rank_intent","rank_personal","rank_velocity","rank_graph","intent_share",
    "today_contact_rate","recent_vs_long","past_conversion","personal_edge","hour_sin","hour_cos"
};
const vector<string> steps = {"exists","age","gap","liked","contact","views","dwell",
    "identity","local","pop","covisits","intent","close","next","cosine","share"};
vector<string> graph_names() {
    auto out = names;
    out.pop_back();
    out.insert(out.end(),graph_scalars.begin(),graph_scalars.end());
    vector<string> global={"all_items","all_msgs","all_favs","all_recent","all_areas",
        "all_msg_age","market_share","all_later","all_msg_liked","all_fav_cvr","all_delay",
        "all_direct","all_repeat","all_cvr","area_items","area_likes","area_msgs","area_recent",
        "area_age","area_share","area_rel","area_rel_msg","area_rel_recent","area_main"};
    out.insert(out.end(),global.begin(),global.end());
    for (int i=0; i<STEPS; i++)
        for (auto &s : steps) out.push_back("step_"+to_string(i)+"_"+s);
    out.push_back("category");
    return out;
}

struct Graph {
    Market &m;
    const Query &q;
    const Profile &me;
    vector<Candidate> &cs;
    BuyerStats buyer;
    vector<Paths> links;
    vector<int> seed;
    vector<Visit> history;
    vector<vector<int>> ranks;
    int base, recent = 0, msg = 0, fav = 0, max_views = 0, max_dwell = 0;
    int last_msg = -NEVER, last_intent = -NEVER;
    float total_intent = 0;
    Graph(Market &market,const Query &query,const Profile &profile,vector<Candidate> &c):
        m(market),q(query),me(profile),cs(c),base(int(c.size())) {}

    Paths &touch(int id) {
        int &k=m.cand_at[id];
        if(k < 0) {
            k=int(cs.size());
            cs.push_back({id});
            links.emplace_back();
        }
        return links[k];
    }
    void add_seed(const Visit &v) {
        if (seed.size() < STEPS) {
            seed.push_back(v.item);
            history.push_back(v);
        }
    }
    void collect() {
        // A fixed-length sequence of last interactions per distinct item.
        for(int j=me.first;j<me.end;j++){
            auto &v=m.visits[j];
            recent += v.last >= q.t-1800;
            msg += v.contacted();
            fav += v.liked();
            max_views=max(max_views,v.views);
            max_dwell=max(max_dwell,v.dwell);
            last_msg=max(last_msg,v.msg);
            last_intent=max(last_intent,max(v.fav,v.msg));
            add_seed(v);
        }
        if (find(seed.begin(),seed.end(),q.anchor)==seed.end()) {
            if (seed.size()==STEPS){seed.pop_back();history.pop_back();}
            add_seed(Visit{q.anchor,q.t,q.t});
        }
        // Extra favorites and messages supply paths, but are outside the GRU window.
        for(int j=me.first;j<me.end && seed.size()<18;j++){
            auto &v=m.visits[j];
            if((v.contacted()||v.liked()) && find(seed.begin(),seed.end(),v.item)==seed.end()){
                seed.push_back(v.item);history.push_back(v);
            }
        }
        for (int s=0;s<int(seed.size());++s) {
            int id=seed[s];
            auto &a=m.items[id];
            auto &own=history[s];
            float strength=(1.f+1.1f*own.liked()+1.4f*own.contacted()+.16f*min(own.views,5))
                 *(.13f+.87f*time_decay(-own.last,2*D)) / powf(a.users+3.f,.49f);
            // Direct paths user -> seed -> other buyer -> target.
            for(auto [u,ix]: a.postings) {
                if(u==q.user) continue;
                auto &p=m.people[u];
                auto &src=m.visits[ix];
                float common=(1.f+.65f*src.liked()+.8f*src.contacted())
                         / sqrtf(2.f+p.end-p.first);
                int limit=min(p.end,p.first+64);
                for(int j=p.first;j<limit;++j) {
                    const auto &v=m.visits[j];
                    int dst=v.item;
                    if(dst==id||m.cand_at[dst]==-2||!m.items[dst].active) continue;
                    Paths &g=touch(dst);
                    const int dt=v.last-src.last;
                    float timing=time_decay(abs(dt),1800);
                    float age=.17f+.83f*time_decay(-v.last,4*D);
                    float w=common*age;
                    float value=w*strength;
                    float intent=2.7f*v.contacted()+v.liked()+.1f*min(v.views,4);
                    if(s<STEPS) {
                        auto &l=g.edges[s];
                        l.visits+=w;
                        l.intent+=w*intent;
                        l.close+=w*timing;
                        l.next+=w*((v.previous==id)+.5f*(dt>0&&dt<3600));
                    }
                    g.votes+=value;
                    g.near+=value*timing;
                    g.after+=value*(v.msg>=src.last && v.msg-src.last<D);
                    g.messages+=value*v.contacted();
                    g.peer_favs+=value*v.liked();
                    g.long_mass+=value*(v.dwell>=30||v.views>=2);
                    g.activated+=value*(src.liked()||src.contacted())*intent;
                    g.from_contact+=value*own.contacted()*intent;
                    g.peak=max(g.peak,value*(1.f+intent+timing));
                    g.witnesses++;
                }
            }
        }
    }
    void diffuse() {
        vector<int> bridges;
        for(int i=0;i<int(cs.size());++i) {
            auto &g=links[i];
            auto &item=m.items[cs[i].id];
            for(auto &e:g.edges) g.sources+=e.visits>0;
            g.similarity = (g.votes+.8f*g.near+3.f*g.messages+g.peer_favs)
                      / powf(3.f+item.users,.35f);
            g.lift=(g.messages+.001f)*(item.users+25.f)/((g.votes+.01f)*(item.contacts+1.f));
            if(g.votes>0 && cs[i].self<0 && item.users>=2) bridges.push_back(i);
        }
        auto cmp=[&](int i,int j){
            return tie(links[i].similarity,cs[i].id)>tie(links[j].similarity,cs[j].id);
        };
        int n=min(16,int(bridges.size()));
        partial_sort(bridges.begin(),bridges.begin()+n,bridges.end(),cmp);
        float total=1e-6f;
        for(int s=0;s<n;++s) total+=links[bridges[s]].similarity;
        // Second diffusion through the strongest unseen items, bounded at each hop.
        for(int s=0;s<n;++s){
            int pos=bridges[s], id=cs[pos].id;
            auto &a=m.items[id];
            float w=links[pos].similarity / (total*sqrtf(2.f+min(64,a.users)));
            for(int r=0;r<min(64,int(a.postings.size()));r++){
                auto [u,ix]=a.postings[r];
                if(u==q.user) continue;
                auto &p=m.people[u];
                auto &src=m.visits[ix];
                float mass=w*(1.f+src.liked()+src.contacted())/sqrtf(2.f+p.end-p.first);
                for(int j=p.first;j<min(p.end,p.first+28);j++){
                    const auto &v=m.visits[j];
                    int dst=v.item;
                    if(dst==id||m.cand_at[dst]==-2||!m.items[dst].active) continue;
                    Paths &g=touch(dst);
                    float b=mass*(.3f+.7f*time_decay(abs(v.last-src.last),2*H))
                           *(.15f+.85f*time_decay(-v.last,3*D));
                    g.second+=b*(1.f+v.liked()+3.f*v.contacted());
                    g.second_msg+=b*v.contacted();
                    g.best_second=max(g.best_second,b);
                    g.related++;
                }
            }
        }
    }
    void build(int k) {
        // The previous top 280 has been sorted. Restore lookup indices.
        for(int i=0;i<base;++i) m.cand_at[cs[i].id]=i;
        links.reserve(2500);
        links.resize(base);
        buyer.compute(m.buyers,q.buyer,m.cut);
        collect();
        diffuse();
        // Surface quickly growing listings and local alternatives.
        for (int id:m.rising) if(m.cand_at[id]!=-2) touch(id);
        for (int j=me.first;j<min(me.end,me.first+4);j++) {
            auto it=m.local.find(m.items[m.visits[j].item].loc);
            if (it!=m.local.end())
                for (int z=0;z<min(36,int(it->second.size()));++z) {
                    int id=it->second[z];
                    if(m.cand_at[id]!=-2) touch(id);
                }
        }
        for (int j=me.first;j<me.end;++j) {
            auto &v=m.visits[j];
            if(m.items[v.item].active && m.cand_at[v.item]!=-2){
                touch(v.item);
                auto &c=cs[m.cand_at[v.item]];
                c.self=j;
                c.rank=j-me.first+1;
            }
        }
        for (auto &[loc,a]:buyer.geo) {
            if(a.n<buyer.top*.5f||a.n<2) continue;
            auto it=m.local.find(loc);
            if(it==m.local.end()) continue;
            for(int j=0;j<min(50,int(it->second.size()));++j) {
                int id=it->second[j];
                if(m.cand_at[id]!=-2) touch(id);
            }
        }
        vector<int> order;
        for(int i=0;i<int(cs.size());++i) {
            auto &c=cs[i];
            auto &it=m.items[c.id];
            auto &g=links[i];
            g.mixed=(g.similarity+1.3f*g.after+.25f*g.from_contact+.2f*g.peak+
               .55f*g.second/powf(2.f+it.users,.38f))*(1.f+.2f*min(5,g.sources));
            g.mixed*=1.f+.4f*(it.loc==m.items[q.anchor].loc);
            if (i>=base) order.push_back(i);
        }
        vector<Candidate> selected;
        auto take=[&](int quota,auto score) {
            int n=min({quota,k-base-int(selected.size()),int(order.size())});
            auto cmp=[&](int i,int j){
                float a=score(i),b=score(j);
                return a==b?cs[i].id>cs[j].id:a>b;
            };
            partial_sort(order.begin(),order.begin()+n,order.end(),cmp);
            for (int j=0;j<n;j++) selected.push_back(cs[order[j]]);
            order.erase(order.begin(),order.begin()+n);
        };
        take((k-base)/3,[&](int i){return links[i].mixed+.5f*links[i].messages;});
        take((k-base)/4,[&](int i){return links[i].second/sqrtf(3.f+m.items[cs[i].id].users);});
        take((k-base)/5,[&](int i){return m.items[cs[i].id].velocity();});
        take(k-base,[&](int i){return links[i].mixed+.001f*m.items[cs[i].id].trend+
            (cs[i].self>=0?.6f:0.f);});
        for(int i:order) m.cand_at[cs[i].id]=-1;
        cs.resize(base);
        cs.insert(cs.end(),selected.begin(),selected.end());
        // cand_at now addresses the path array, not the sorted candidate array.
        for(auto &c:cs) total_intent+=links[m.cand_at[c.id]].messages;
        vector<int> idx(cs.size());
        for (int i=0;i<int(idx.size());i++) idx[i]=i;
        auto rank=[&](auto score) {
            vector<int> r(cs.size());
            vector<float> val(cs.size());
            for(int i:idx) val[i]=score(cs[i],m.items[cs[i].id],links[m.cand_at[cs[i].id]]);
            sort(idx.begin(),idx.end(),[&](int i,int j){return val[i]>val[j];});
            int prev=0;
            for(int i=0;i<int(idx.size());++i){
                if(i>0&&val[idx[i]]<val[idx[i-1]]) prev=i;
                r[idx[i]]=val[idx[i]]>0?prev+1:1000;
            }
            ranks.push_back(move(r));
        };
        rank([](auto&,auto&,auto &g){return g.votes;});
        rank([](auto&,auto&,auto &g){return g.messages;});
        rank([](auto&,auto&,auto &g){return g.second;});
        rank([](auto&,auto &it,auto&){return it.trend;});
        rank([](auto&,auto &it,auto&){return it.contacts+.5f*it.likes;});
        rank([](auto &c,auto&,auto&){return c.personal;});
        rank([](auto&,auto &it,auto&){return it.velocity();});
        rank([](auto&,auto&,auto &g){return g.mixed;});
    }
    void append(vector<float> &out,int i,const Local &p){
        auto &c=cs[i];
        auto &g=links[m.cand_at[c.id]];
        auto &item=m.items[c.id];

        const Visit blank={-1,-NEVER,-NEVER};
        auto &v=c.self<0?blank:m.visits[c.self];
        float n=me.end-me.first+1, users=item.users+1.f;
        float phase=6.2831853f*(m.cut%D)/D;
        auto loc=m.local.find(item.loc);
        float local_size=loc==m.local.end()?0.f:float(loc->second.size());
        float x[]={
            float(g.sources),float(g.witnesses),g.votes,g.messages,g.peer_favs,g.peak,
            g.messages/(g.votes+.005f),g.similarity,g.lift,g.near,g.long_mass,g.after,
            g.activated,g.from_contact,g.second,g.second_msg,g.best_second,float(g.related),
            g.mixed,float(i>=base),item.quick/users,item.converted/(3.f+item.likes),
            float(v.views>1&&v.last-v.first>1800),item.users?float(item.first-q.t)/H:0.f,
            float(item.users&&item.first>q.t),item.velocity(),(item.u1+.5f)/(item.u24+3.f),
            float(item.u24),float(item.u72-item.u24),float(item.m24),float(item.m72-item.m24),
            float(item.converted),item.wide/users,item.narrow/users,item.rare/users,
            item.single/(item.contacts+2.f),msg/n,fav/n,float(recent),float(v.last_dwell>=0&&v.last_dwell<=5),
            float(p.n),float(p.last>=q.t-600),float(p.n>=2),v.recent/(1.f+recent),
            float(max_views),v.dwell/(1.f+max_dwell),c.self<0?-1.f:float(v.last-q.t),
            hours(last_intent),hours(last_msg),local_size/(1.f+m.popular.size()),
            (p.n+.25f)/sqrtf(1.f+local_size),
            float(ranks[0][i]),float(ranks[1][i]),float(ranks[2][i]),float(ranks[3][i]),
            float(ranks[4][i]),float(ranks[5][i]),float(ranks[6][i]),float(ranks[7][i]),
            g.messages/(.005f+total_intent),(item.m1+.25f)/(item.u1+4.f),
            (item.m6+1.f)/(item.contacts+2.f),(item.contacts-item.m24+.5f)/(users-item.u24+10.f),
            g.similarity*(c.self>=0),sinf(phase),cosf(phase)
        };
        if (size(x)!=graph_scalars.size()) throw logic_error("wrong graph dimension");
        out.insert(out.end(),begin(x),end(x));
        buyer.append(out,item.loc,me.end-me.first,q.t);
        for(int s=0;s<STEPS;s++){
            if (s>=int(seed.size())){
                out.insert(out.end(),steps.size(),0.f);
                continue;
            }
            auto &src=history[s];
            auto &a=m.items[src.item];
            auto &e=g.edges[s];
            float z[]={1.f,hours(src.last),float(abs(q.t-src.last)),float(src.liked()),
                float(src.contacted()),float(src.views),float(src.dwell),float(src.item==c.id),
                float(a.loc==item.loc),float(a.users),e.visits,e.intent,e.close,e.next,
                100*e.visits/sqrtf((a.users+1.f)*users),e.intent/(e.visits+.02f)};
            if (size(z)!=steps.size()) throw logic_error("wrong sequence dimension");
            out.insert(out.end(),begin(z),end(z));
        }
    }
};
