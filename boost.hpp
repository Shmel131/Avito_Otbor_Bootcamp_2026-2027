// A query-local kernel ridge model. History is the design set, other buyers
// are the sparse coordinates. Shrink correlated seeds before scoring items.
constexpr int MAX_SEEDS=24;
struct Support {
    int person, mask=0;
    float value[MAX_SEEDS]{};
    int age[MAX_SEEDS]{};
    float fit=0, fit_action=0, power=0, sim=0;
};
struct Vote {
    float ridge=0, raw=0, ridge_action=0, wish=0, chat=0, align=0, tempo=0, similar=0;
    float jaccard=0, near=0, recent=0, rarity=0, user_msg=0, user_fav=0;
    float strong=0, strong_msg=0, strong_fav=0, best=0;
    int size=0, multi=0, from_msg=0, same_fav=0;
};
const vector<string> boost_features={
    "kernel","kernel_norm","kernel_action","kernel_view","kernel_message","kernel_like",
    "kernel_align","kernel_tempo","kernel_sim","kernel_jaccard","kernel_near",
    "kernel_recent","kernel_rarity","kernel_cobuy","kernel_cofav","kernel_strong",
    "kernel_strong_msg","kernel_strong_fav","kernel_best","kernel_count","kernel_multi",
    "kernel_both_sent","kernel_both_fav","kernel_cvr","kernel_fvr","kernel_coverage",
    "kernel_rare_ratio","kernel_msg_lift","kernel_fav_lift","rank_kernel","rank_similarity",
    "rank_graph_buy","rank_time","rank_repeat",
    "own_age_minutes","own_before_anchor","own_view_age","favorite_minus_last_view",
    "own_after_fav","visit_span_mins","messages_after_my_view","visits_after_my_view",
    "favorites_after_my_view","own_days","own_repeat_sessions","own_last_gap","own_max_gap",
    "my_rank_views","my_rank_likes","own_first_hour","dwell_share","own_hour_count",
    "last_seen_before_contact","gap_from_msg","first_unanswered","unique_my_fav",
    "time_on_listing","time_vs_user","message_vs_age","before_last_fav",
    "current_10m","past_10m","active_3h","converted_3h","favorited_3h",
    "rate_3h","exposure_3h","old_24h","new_day","today_rise","spike","fresh_messages",
    "launch_minutes","since_update","since_fav","since_message","messages_after_fav",
    "same_hour_visits","same_hour_contacts","local_age","contact_gap","last_seen_lag",
    "weekly_visits","weekly_msgs","weekly_cvr","previous_week_rate","first_visit_cvr",
    "user_first_fav","user_first_msg","user_daily_msg","user_returning","user_unique_ratio",
    "user_time_density","active_days","user_contacts_per_day","market_contacts_per_user",
    "recent_days","days_since_repeat","seller_quality","near_buy","global_click_time",
    "global_next_same","global_next_fav","global_previous_gap","global_actions_after",
    "global_last_market","global_return","contact_days","sim_user_time"
};
struct LocalKernel {
    Market &m;
    const Query &q;
    Profile me;
    const vector<Candidate>& cs;
    vector<Vote> votes;
    vector<vector<int>> ranks;
    vector<int> sources, acted, watched;
    vector<Action> all;
    int contacts=0,favs=0,views=0,returns=0,first=0,lastmsg=-NEVER,lastfav=-NEVER;
    int nfav=0, firstmsg=0,firstfav=0;
    unsigned dates=0;
    float dwell=0;
    LocalKernel(Market &market,const Query &query,Profile buyer,const vector<Candidate> &pool)
        :m(market),q(query),me(buyer),cs(pool) {}
    static void solve(float a[MAX_SEEDS][MAX_SEEDS],float *b,float *c,int n) {
        // Positive definite Gram matrix with strictly positive diagonal regulariser.
        for(int i=0;i<n;i++){
            float inv=1.f/a[i][i];
            for(int j=i+1;j<n;j++){
                float scale=a[j][i]*inv;
                if(!scale) continue;
                for(int k=i+1;k<n;k++)a[j][k]-=scale*a[i][k];
                b[j]-=b[i]*scale;c[j]-=c[i]*scale;
            }
        }
        for(int i=n-1;i>=0;i--){
            for(int k=i+1;k<n;k++){
                b[i]-=a[i][k]*b[k];c[i]-=a[i][k]*c[k];
            }
            b[i]/=a[i][i];c[i]/=a[i][i];
        }
    }
    void build() {
        votes.resize(cs.size());
        for(int i=0;i<int(cs.size());++i)m.lookup[cs[i].id]=i;
        if(m.buyers) {
            const auto &r=m.buyers->rows;
            auto pos=lower_bound(r.begin(),r.end(),q.buyer,[](const Action &v,int id){return v.user<id;});
            for(;pos!=r.end()&&pos->user==q.buyer;++pos)
                if(pos->t<m.cut)all.push_back({pos->user,pos->item,pos->t-m.cut,pos->kind,pos->loc});
            sort(all.begin(),all.end(),[](const auto &a,const auto &b){
                return tie(a.t,a.kind,a.item)<tie(b.t,b.kind,b.item);
            });
        }
        for(int j=me.first;j<me.end;j++) {
            auto &v=m.visits[j];
            first=min(first,v.first);
            lastmsg=max(lastmsg,v.msg);lastfav=max(lastfav,v.fav);
            if(v.contacted())firstmsg=min(firstmsg,v.msg);
            if(v.liked())firstfav=min(firstfav,v.fav);
            contacts+=v.contacted();favs+=v.liked();views+=v.views;
            dates|=1u<<min(31,(-v.last)/D);
            nfav+=v.liked()&&!v.contacted()&&v.item!=q.anchor;
            returns+=v.views>1;
            dwell+=max(v.last_dwell,0);
            if(j-me.first<14)sources.push_back(j);
            else if(v.contacted()||v.liked())acted.push_back(j);
            else if(v.views>=2)watched.push_back(j);
        }
        sources.insert(sources.end(),acted.begin(),acted.end());
        sources.insert(sources.end(),watched.begin(),watched.end());
        int n=min(int(sources.size()),MAX_SEEDS);
        float gram[MAX_SEEDS][MAX_SEEDS]{},coef[MAX_SEEDS]{},action[MAX_SEEDS]{};
        vector<Support> peers;
        peers.reserve(512);
        for(int i=0;i<n;i++){
            auto &v=m.visits[sources[i]];
            auto &a=m.items[v.item];
            float recent=.1f+.9f*time_decay(-v.last,3*D);
            coef[i]=recent*(1+.18f*min(v.views,5)+.5f*(v.item==q.anchor));
            action[i]=recent*(2*v.contacted()+v.liked()+.1f*v.views);
            for(auto [user,j]:a.postings){
                if(user==q.user) continue;
                int &id=m.peer_at[user];
                if(id==-1){id=int(peers.size());peers.push_back({user});}
                auto &p=peers[id];
                auto &profile=m.people[user];
                auto &b=m.visits[j];
                float rarity=1.f/sqrtf(3.f+profile.end-profile.first);
                p.mask|=(1<<i);
                p.value[i]=rarity*(1.f+.9f*b.liked()+1.8f*b.contacted()+.18f*min(5,b.views))
                    *(.28f+.72f*time_decay(-b.last,9*D))/powf(1.f+a.users,.27f);
                p.age[i]=b.last;
                p.power+=p.value[i]*coef[i];
                p.sim+=p.value[i]*action[i];
            }
        }
        for(auto &p:peers){
            m.peer_at[p.person]=-1;
            for(int r=p.mask;r;r&=r-1){
                int a=__builtin_ctz(r);
                for(int z=p.mask;z;z&=z-1){
                    int b=__builtin_ctz(z);
                    gram[a][b]+=p.value[a]*p.value[b];
                }
            }
        }
        for(int i=0;i<n;i++)gram[i][i]+=.08f;
        solve(gram,coef,action,n);
        for(auto &p:peers){
            for(int r=p.mask;r;r&=r-1){
                int a=__builtin_ctz(r);
                p.fit+=p.value[a]*coef[a];
                p.fit_action+=p.value[a]*action[a];
            }
        }
        auto cmp=[](const Support &a,const Support &b){
            return a.power+a.sim>b.power+b.sim;
        };
        if(peers.size()>450){
            nth_element(peers.begin(),peers.begin()+450,peers.end(),cmp);
            peers.resize(450);
        }
        for(const auto &p:peers) {
            auto &person=m.people[p.person];
            int size=person.end-person.first,shared=__builtin_popcount(p.mask);
            float jac=float(shared)/(size+n-shared+2);
            float norm=1.f/sqrtf(3.f+size);
            for(int j=person.first;j<min(person.end,person.first+96);++j) {
                const auto &v=m.visits[j];
                int pos=m.lookup[v.item];
                if(pos<0)continue;
                auto &g=votes[pos];
                float kernel=p.fit,act=p.fit_action,base=p.power, interest=p.sim;
                int dt=NEVER, match=0, recent=0;bool message=false,favorite=false;
                for(int r=p.mask;r;r&=r-1){
                    int a=__builtin_ctz(r);
                    const auto &src=m.visits[sources[a]];
                    if(src.item==v.item) {
                        kernel-=p.value[a]*coef[a];act-=p.value[a]*action[a];continue;
                    }
                    ++match;
                    dt=min(dt,abs(p.age[a]-v.last));
                    message|=src.contacted();
                    favorite|=src.liked();
                    recent+=v.msg>p.age[a]&&v.msg-p.age[a]<=D;
                }
                if(!match)continue;
                float weight=norm*(.15f+.85f*time_decay(-v.last,6*D));
                float intent=1+.9f*v.liked()+1.8f*v.contacted()+.18f*min(v.views,5);
                float sim=weight*base;
                float w=sim*(1.f+1.5f*min(5,match-1));
                g.ridge+=kernel*weight*intent;
                g.raw+=sim;
                g.ridge_action+=act*weight*intent;
                g.wish+=v.liked()*kernel*weight;
                g.chat+=v.contacted()*kernel*weight;
                g.align+=sim*intent*(recent>0);
                g.tempo+=sim*intent*time_decay(dt,300);
                g.similar+=sim*intent;
                g.jaccard+=jac*jac*intent;
                g.near+=w*intent*time_decay(dt,3*H);
                g.recent+=w*intent*time_decay(-v.last,6*H);
                g.rarity+=w*norm*intent;
                g.user_msg+=interest*weight*v.contacted();
                g.user_fav+=interest*weight*v.liked();
                g.strong+=w;
                g.strong_msg+=w*v.contacted();
                g.strong_fav+=w*v.liked();
                g.best=max(g.best,sim*intent);
                g.size++;
                g.multi+=match>=2;
                g.from_msg+=message&&v.contacted();
                g.same_fav+=favorite&&v.liked();
            }
        }
        for(auto &c:cs)m.lookup[c.id]=-1;
        vector<int> idx(cs.size());
        for (int i=0;i<int(idx.size());i++)idx[i]=i;
        auto rank=[&](auto fn){
            vector<int> r(cs.size());
            vector<float> score(cs.size());
            for(int i:idx)score[i]=fn(i,votes[i],m.items[cs[i].id]);
            sort(idx.begin(),idx.end(),[&](int a,int b){return score[a]>score[b];});
            int place=0;
            for(int j=0;j<int(idx.size());j++){
                if(j>0&&score[idx[j]]<score[idx[j-1]])place=j;
                r[idx[j]]=score[idx[j]]>0?place+1:999;
            }
            ranks.push_back(move(r));
        };
        rank([](int,auto &g,auto &a){return g.ridge/powf(a.users+2.f,.27f);});
        rank([](int,auto &g,auto &a){return g.jaccard/sqrtf(a.users+3.f);});
        rank([](int,auto &g,auto &a){return (g.chat+g.strong_msg+.5f*g.user_msg)/sqrtf(a.users+3.f);});
        rank([](int,auto &g,auto &){return g.tempo+g.near;});
        rank([&](int i,auto&,auto&){
            int j=cs[i].self;
            if(j<0)return 0.f;
            auto &v=m.visits[j];
            return time_decay(-v.last,2*D)*(1+3.f*v.liked()+v.views+.02f*v.dwell);
        });
    }
    void append(vector<float>&out,int idx) const {
        auto &g=votes[idx];
        auto &c=cs[idx];
        auto &a=m.items[c.id];
        auto &p=m.pulses[c.id];
        const Visit blank={-1,-NEVER,-NEVER};
        bool seen=c.self>=0;
        auto &v=seen?m.visits[c.self]:blank;
        float own=0,ownlikes=0,later=0,passed=0,liked=0,hour=0,total_time=0;
        int gap=NEVER,gapmsg=NEVER,before=0;
        if(seen){
            for(int j=me.first;j<me.end;j++){
                auto &w=m.visits[j];
                if(w.item==c.id)continue;
                later+=w.last>v.last;
                passed+=w.msg>v.last;
                liked+=w.fav>v.last;
                own+=w.view>v.view;
                ownlikes+=w.fav>v.fav;
                hour+=abs(w.last-v.last)<=H;
                gap=min(gap,abs(w.last-v.last));
                if(w.contacted())gapmsg=min(gapmsg,abs(w.msg-v.last));
                before+=w.last>v.last && !w.contacted();
            }
        }
        int global_dwell=-1,prev=-1,after=-1,same=0,fav_next=0,again=0;
        if(seen&&v.view!=-NEVER) {
            auto at=lower_bound(all.begin(),all.end(),v.view,[](const Action&e,int t){return e.t<t;});
            while(at!=all.end()&&at->t==v.view&&at->item!=a.raw)++at;
            if(at!=all.end()&&at->t==v.view){
                after=int(all.end()-at)-1;
                if(at!=all.begin())prev=at->t-(at-1)->t;
                if(after) {
                    global_dwell=(at+1)->t-at->t;
                    same=(at+1)->item==a.raw;
                    fav_next=(at+1)->kind==FAV;
                }
                again=at!=all.begin()&&(at-1)->item==a.raw;
            }
        }
        float u=a.users+1.f, n=me.end-me.first+1.f;
        auto age=[](int t){return t==-NEVER?-1.f:float(-t)/60;};
        total_time=v.elapsed;
        float x[]={
            g.ridge,g.ridge/powf(u+1,.27f),g.ridge_action,g.raw,g.chat,g.wish,
            g.align,g.tempo,g.similar,g.jaccard,g.near,g.recent,g.rarity,g.user_msg,g.user_fav,
            g.strong,g.strong_msg,g.strong_fav,g.best,float(g.size),float(g.multi),
            float(g.from_msg),float(g.same_fav),g.strong_msg/(.0001f+g.strong),
            g.strong_fav/(.0001f+g.strong),g.size/u,g.rarity/(g.similar+.001f),
            (g.strong_msg+.001f)*(u+5)/((a.contacts+.5f)*(g.strong+.01f)),
            (g.strong_fav+.001f)*(u+5)/((a.likes+.5f)*(g.strong+.01f)),
            float(ranks[0][idx]),float(ranks[1][idx]),float(ranks[2][idx]),float(ranks[3][idx]),float(ranks[4][idx]),
            age(v.last),seen?float(q.t-v.last)/60.f:-1.f,age(v.view),
            v.liked()&&v.view!=-NEVER?float(v.fav-v.view)/60.f:0.f,
            float(v.liked()&&v.view>v.fav),float(v.last-v.first)/60,
            passed,later,liked,float(__builtin_popcount(v.days)),float(v.sessions),
            float(v.lastgap),float(v.maxgap),own,ownlikes,seen?float(v.first>=q.t-H):0,
            v.dwell/(dwell+1),hour,float(seen&&v.last<lastmsg),gapmsg==NEVER?-1.f:float(gapmsg)/60.f,
            float(seen&&before==0),float(v.liked()&&nfav==1),
            total_time,total_time/(dwell+1.f),float(a.contacts+1)/(u+5),
            float(seen&&v.last<lastfav),float(p.m10),float(p.prev10),float(p.h3),float(p.c3),
            float(p.f3),(p.c3+.3f)/(p.h3+5.f),p.h3/(u+2.f),float(a.u24-p.today),
            float(p.today),float(p.today+1)/(p.prevday+1.f),(p.m10+.25f)/(p.prev10+1.f),
            float(p.new24),a.users?age(a.first):-1.f,age(a.last),age(p.lastfav),age(a.last_msg),
            float(p.late),float(p.weekhour),float(p.weekmsg),a.users?float(a.first-q.t)/60.f:0,
            a.last_msg==-NEVER?-1.f:float(a.last-a.last_msg)/60.f,
            seen?float(a.last-v.last)/60.f:-1.f,float(p.w),float(p.mw),(p.mw+.5f)/(p.w+12.f),
            (a.contacts-p.mw+.5f)/(u-p.w+15.f),p.inst/u,
            float(-firstfav)/H,float(-firstmsg)/H,float(contacts)/(1+(-first)/float(D)),
            returns/n,n/(1.f+views),n/(1.f+float(-first)/H),float(__builtin_popcount(dates)),
            contacts/(1.f+__builtin_popcount(dates)),contacts/n,float(__builtin_popcount(p.dates)),
            gap==NEVER?-1.f:float(gap)/H,p.quality/(3.f+u),p.fast/(a.contacts+2.f),
            float(global_dwell),float(same),float(fav_next),float(prev),float(after),
            float(!all.empty()&&all.back().t==q.t),float(again),float(__builtin_popcount(p.mdates)),
            g.near/(g.strong+.001f)
        };
        if (size(x)!=boost_features.size())
            throw logic_error("boost dimensions: "+to_string(size(x))+" vs "+to_string(boost_features.size()));
        out.insert(out.end(),begin(x),end(x));
    }
};
