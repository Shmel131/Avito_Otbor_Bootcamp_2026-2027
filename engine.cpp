// One (microcategory, region) per invocation. Integers for time are seconds relative
// to the snapshot. No future action is used to initialise an item or a user feature.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>
namespace py = pybind11;
using namespace std;
using Matrix = py::array_t<int, py::array::c_style | py::array::forcecast>;
constexpr int H = 3600, D = 86400, NEVER = 1000 * D;
constexpr int VIEW = 0, FAV = 1, MSG = 2;
inline float time_decay(int age, int scale) { return expf(-float(age) / scale); }
inline float hours(int t) { return t == -NEVER ? -1.f : -t / 3600.f; }

struct Action {
    int user, item, t, kind, loc;
};
struct Visit {
    int item, first, last, view = -NEVER, fav = -NEVER, msg = -NEVER;
    int views = 0, recent = 0, dwell = 0;
    bool contacted() const { return msg != -NEVER; }
    bool liked() const { return fav != -NEVER; }
};
struct Profile {
    int first, end;
};
struct Query {
    int pos, user, anchor, t;
    vector<int> truth;
};
struct Item {
    int raw, loc = 0, first = NEVER, last = -NEVER, last_msg = -NEVER;
    bool active = false;
    int users = 0, views = 0, likes = 0, contacts = 0, u1 = 0, u6 = 0, u24 = 0, u72 = 0, f24 = 0,
        m6 = 0, m24 = 0, m72 = 0;
    float trend = 0;
    vector<pair<int, int>> postings;
    void observe(const Visit &v) {
        first = min(first, v.first);
        last = max(last, v.last);
        ++users;
        views += v.views;
        likes += v.liked();
        contacts += v.contacted();
        u1 += v.last >= -H;
        u6 += v.last >= -6 * H;
        u24 += v.last >= -D;
        u72 += v.last >= -3 * D;
        f24 += v.fav >= -D;
        m6 += v.msg >= -6 * H;
        m24 += v.msg >= -D;
        m72 += v.msg >= -3 * D;
        last_msg = max(last_msg, v.msg);
    }
    void popularity() {
        float traffic = 2 * u1 + u6 + .45f * u24 + .10f * u72 + .012f * users;
        float intent =
            2.5f * f24 + 5.f * m6 + 3.f * m24 + .65f * m72 + .1f * contacts + .04f * likes;
        trend = (traffic + intent) * (.75f + 5 * (contacts + 2.f) / (users + 45.f));
    }
};
struct Neighbor {
    int who;
    float sim = 0, anchor = 0;
    int matches = 0, time = 0;
    float delta = 0;
};
struct Candidate {
    int id, self = -1, rank = 0;
    float personal = 0, knn = 0, score = 0;
    int co = 0, co_msg = 0, co_fav = 0, after = 0, near = 0, from_anchor = 0, anchor_msg = 0;
    float mass = 0, msg = 0, fav = 0, close = 0, top = 0, best = 0, anchor_mass = 0;
};
struct Local {
    int n = 0, msg = 0, fav = 0, last = -NEVER;
};
struct Output {
    vector<float> features;
    vector<int> ids, meta;
    vector<uint8_t> labels;
};
struct Market {
    vector<Item> items;
    unordered_map<int, int> byid;
    vector<Visit> visits;
    vector<Profile> people;
    vector<Query> queries;
    vector<int> popular;
    unordered_map<int, vector<int>> local;
    // Reuse these tables across queries. Reset just the entries touched by a query.
    vector<int> peer_at, cand_at;
    int add(int raw) {
        auto p = byid.emplace(raw, int(items.size()));
        if (p.second)
            items.push_back(Item{raw});
        return p.first->second;
    }
    void index(Matrix &history, Matrix &catalog, Matrix &req, int cutoff, bool train);
    void recommend(const Query &q, int k, int category, Output &out);
};

// At historical cutoffs the current catalog would leak survival information.
// Use only items observed in the prefix, retaining unseen targets in the denominator.
void Market::index(Matrix &history, Matrix &catalog, Matrix &req, int cutoff, bool train) {
    int n = history.shape(0);
    byid.reserve(n / 3 + catalog.shape(0));
    items.reserve(n / 4 + catalog.shape(0));
    if (!train) {
        for (int i = 0; i < catalog.shape(0); i++) {
            auto row = catalog.data(i);
            int j = add(row[0]);
            items[j].loc = row[1];
            items[j].active = true;
        }
    }
    vector<Action> events;
    unordered_map<int, vector<int>> labels;
    events.reserve(n);
    for (int i = 0; i < n; i++) {
        auto r = history.data(i);
        int t = r[3] - cutoff;
        if (t >= 0) {
            if (train && t < D && r[4] == MSG)
                labels[r[0]].push_back(r[1]);
            continue;
        }
        int id = add(r[1]);
        events.push_back({r[0], id, t, r[4], r[2]});
    }
    if (train && labels.empty())
        return;
    sort(events.begin(), events.end(), [](const Action &a, const Action &b) {
        return tie(a.user, a.t, a.kind, a.item) < tie(b.user, b.t, b.kind, b.item);
    });
    unordered_map<int, int> wanted;
    if (!train) {
        for (int r = 0; r < req.shape(0); r++) {
            auto p = req.data(r);
            queries.push_back({p[0], -1, byid.at(p[2]), p[3], {}});
            if (!wanted.emplace(p[1], int(queries.size() - 1)).second)
                throw runtime_error("Expected one anchor per user and market");
        }
    }
    vector<int> seen(items.size(), -1);
    visits.reserve(events.size());
    for (int i = 0, m = int(events.size()); i < m;) {
        int u = events[i].user, start = int(visits.size());
        int anchor = -1, at = -NEVER;
        while (i < m && events[i].user == u) {
            const auto &a = events[i++];
            auto &it = items[a.item];
            if (train || !it.active) {
                if (a.t >= it.last) {
                    it.loc = a.loc;
                    it.last = a.t;
                }
                if (train)
                    it.active = true;
            }
            int &idx = seen[a.item];
            if (idx < start) {
                idx = int(visits.size());
                visits.push_back({a.item, a.t, a.t});
            }
            auto &v = visits[idx];
            v.last = a.t;
            if (a.kind == VIEW) {
                ++v.views;
                v.recent += a.t >= -6 * H;
                v.view = a.t;
                if (i < m && events[i].user == u && events[i].t - a.t < 600)
                    v.dwell = max(v.dwell, events[i].t - a.t);
                if (a.t >= -6 * H) {
                    anchor = a.item;
                    at = a.t;
                }
            } else if (a.kind == FAV)
                v.fav = a.t;
            else if (a.kind == MSG)
                v.msg = a.t;
        }
        int end = int(visits.size()), user = int(people.size());
        people.push_back({start, end});
        if (train && anchor != -1) {
            auto l = labels.find(u);
            if (l != labels.end()) {
                vector<int> target;
                for (int raw : l->second) {
                    if (raw == items[anchor].raw)
                        continue;
                    auto p = byid.find(raw);
                    if (p != byid.end() && seen[p->second] >= start &&
                        visits[seen[p->second]].contacted())
                        continue;
                    target.push_back(raw);
                }
                sort(target.begin(), target.end());
                target.erase(unique(target.begin(), target.end()), target.end());
                if (!target.empty())
                    queries.push_back({u, user, anchor, at, move(target)});
            }
        } else if (!train) {
            auto pos = wanted.find(u);
            if (pos != wanted.end())
                queries[pos->second].user = user;
        }
        sort(visits.begin() + start, visits.end(), [](const Visit &a, const Visit &b) {
            return tie(a.last, a.item) > tie(b.last, b.item);
        });
        for (int j = start; j < end; j++) {
            const auto &v = visits[j];
            auto &it = items[v.item];
            it.observe(v);
            it.postings.emplace_back(user, j);
        }
    }
    if (queries.empty())
        return;
    // Cap the number of peer profiles traversed for a viral item.
    for (int j = 0; j < int(items.size()); j++) {
        auto &it = items[j];
        it.popularity();
        if (it.postings.size() > 384) {
            auto &p = it.postings;
            partial_sort(p.begin(), p.begin() + 384, p.end(), [&](auto a, auto b) {
                const auto &x = visits[a.second], &y = visits[b.second];
                return make_pair(x.last, a.first) > make_pair(y.last, b.first);
            });
            p.resize(384);
        }
        if (it.active) {
            popular.push_back(j);
            local[it.loc].push_back(j);
        }
    }
    auto order = [&](vector<int> &v, int cap) {
        auto cmp = [&](int x, int y) {
            return tie(items[x].trend, items[x].raw) > tie(items[y].trend, items[y].raw);
        };
        partial_sort(v.begin(), v.begin() + min(cap, int(v.size())), v.end(), cmp);
    };
    order(popular, 200);
    for (auto &kv : local)
        order(kv.second, 110);
    peer_at.resize(people.size(), -1);
    cand_at.resize(items.size(), -1);
}

const vector<string> names = {"retrieval",
                              "retrieval_rank",
                              "personal",
                              "knn",
                              "same_location",
                              "location_share",
                              "loc_contacts",
                              "loc_likes",
                              "loc_age",
                              "seen",
                              "my_views",
                              "my_recent_views",
                              "my_like",
                              "my_last",
                              "my_first",
                              "my_span",
                              "my_fav_age",
                              "my_dwell",
                              "my_rank",
                              "gap_anchor",
                              "my_after_anchor",
                              "last_in_session",
                              "users",
                              "views",
                              "favorites",
                              "contacts",
                              "contacts_per_user",
                              "favorites_per_user",
                              "views_per_user",
                              "u1h",
                              "u6h",
                              "u24h",
                              "u72h",
                              "f24h",
                              "m6h",
                              "m24h",
                              "m72h",
                              "recent_cvr",
                              "recent_share",
                              "momentum",
                              "item_age",
                              "item_recency",
                              "last_contact",
                              "pop",
                              "rel_pop",
                              "relative_to_anchor",
                              "relative_age",
                              "neighbors",
                              "peer_msgs",
                              "peer_favs",
                              "mass",
                              "msg_mass",
                              "fav_mass",
                              "peer_cvr",
                              "similarity_max",
                              "best_match",
                              "close_mass",
                              "near",
                              "after",
                              "anchor_neighbors",
                              "anchor_contacts",
                              "anchor_mass",
                              "anchor_fraction",
                              "history_size",
                              "my_contacts",
                              "my_likes",
                              "my_recent",
                              "anchor_age",
                              "anchor_users",
                              "anchor_favs",
                              "anchor_contacted",
                              "anchor_liked",
                              "market_size",
                              "category"};

void Market::recommend(const Query &q, int k, int category, Output &out) {
    const auto &anchor = items[q.anchor];
    const Profile me = q.user < 0 ? Profile{0, 0} : people[q.user];
    int size = me.end - me.first, nmsg = 0, nfav = 0, recent = 0, anchor_contact = 0,
        anchor_like = 0;
    unordered_map<int, Local> prefs;
    vector<Candidate> candidates;
    candidates.reserve(512);
    auto candidate = [&](int id) -> Candidate & {
        int &z = cand_at[id];
        if (z == -1) {
            z = int(candidates.size());
            candidates.push_back({id});
        }
        return candidates[z];
    };
    vector<pair<int, float>> seeds = {{q.anchor, 1.5f}};
    for (int j = me.first; j < me.end; j++) {
        const auto &v = visits[j];
        int id = v.item;
        auto &p = prefs[items[id].loc];
        ++p.n;
        p.msg += v.contacted();
        p.fav += v.liked();
        p.last = max(p.last, v.last);
        nmsg += v.contacted();
        nfav += v.liked();
        recent += v.recent;
        if (id == q.anchor) {
            anchor_contact = v.contacted();
            anchor_like = v.liked();
            continue;
        }
        if (items[id].active && !v.contacted()) {
            auto &c = candidate(id);
            c.self = j;
            c.rank = j - me.first + 1;
            c.personal = (1.f + 1.6f * v.liked() + .38f * min(5, v.views)) *
                         (.22f * time_decay(-v.last, 7 * D) + time_decay(-v.last, 12 * H));
        } else
            cand_at[id] = -2;
        if (seeds.size() < 8 || (seeds.size() < 12 && (v.contacted() || v.liked()))) {
            float intent = 1 + .9f * v.liked() + .65f * v.contacted() + .15f * min(4, v.views);
            seeds.emplace_back(id, intent * (.18f + .82f * time_decay(-v.last, 2 * D)));
        }
    }
    cand_at[q.anchor] = -2;
    // Weighted user-nearest-neighbors, plus explicit anchor -> target transitions.
    vector<Neighbor> peers;
    for (auto [id, weight] : seeds) {
        auto &it = items[id];
        float source = weight / powf(5.f + it.users, .38f);
        for (auto [u, j] : it.postings) {
            if (u == q.user)
                continue;
            int &pos = peer_at[u];
            if (pos == -1) {
                pos = int(peers.size());
                peers.push_back({u});
            }
            auto &p = peers[pos];
            const auto &v = visits[j];
            float similarity = source * (1 + .45f * v.liked() + .55f * v.contacted()) *
                               (.35f + .65f * time_decay(-v.last, 10 * D));
            if (similarity > p.delta || p.matches == 0) {
                p.time = v.last;
                p.delta = similarity;
            }
            p.sim += similarity;
            ++p.matches;
            if (id == q.anchor)
                p.anchor = similarity;
        }
    }
    for (auto &p : peers) {
        auto &user = people[p.who];
        p.sim *= (1 + .14f * min(5, p.matches - 1)) / sqrtf(5.f + user.end - user.first);
        peer_at[p.who] = -1;
    }
    if (peers.size() > 160) {
        auto cmp = [](const auto &a, const auto &b) {
            return tie(a.sim, a.who) > tie(b.sim, b.who);
        };
        nth_element(peers.begin(), peers.begin() + 160, peers.end(), cmp);
        peers.resize(160);
    }
    for (const auto &p : peers) {
        const auto &user = people[p.who];
        for (int j = user.first; j < min(user.end, user.first + 40); j++) {
            const auto &v = visits[j];
            int id = v.item;
            if (cand_at[id] == -2 || !items[id].active)
                continue;
            auto &c = candidate(id);
            int gap = abs(v.last - p.time);
            float w = p.sim * (.32f + .68f * time_decay(-v.last, 8 * D));
            ++c.co;
            c.mass += w;
            c.top = max(c.top, w);
            c.best = max(c.best, float(p.matches));
            if (v.contacted()) {
                ++c.co_msg;
                c.msg += w;
            }
            if (v.liked()) {
                ++c.co_fav;
                c.fav += w;
            }
            c.near += gap < 1800;
            c.close += w * time_decay(gap, 3 * H);
            c.after += v.msg >= p.time && v.msg - p.time < D;
            if (p.anchor > 0) {
                ++c.from_anchor;
                c.anchor_msg += v.contacted();
                c.anchor_mass += w;
            }
        }
    }
    auto add_hot = [&](const vector<int> &list, int limit) {
        for (int j = 0; j < min(int(list.size()), limit); j++)
            if (cand_at[list[j]] != -2)
                candidate(list[j]);
    };
    add_hot(popular, 140);
    if (local.count(anchor.loc))
        add_hot(local.at(anchor.loc), 80);
    if (int(candidates.size()) < k)
        add_hot(popular, int(popular.size()));
    float peak = popular.empty() ? 0.f : items[popular[0]].trend;
    float top = 0;
    for (auto &c : candidates) {
        const auto &it = items[c.id];
        c.knn = (c.mass + .75f * c.close + 3.7f * c.msg + 1.4f * c.fav + .35f * c.anchor_mass) /
                powf(5.f + it.users, .29f);
        top = max(top, c.knn);
    }
    for (auto &c : candidates) {
        const auto &it = items[c.id];
        bool same = it.loc == anchor.loc;
        float rel = it.trend / (1 + peak);
        float affinity = c.knn / (.02f + top);
        float local_prior = same ? 1.4f : 1.f;
        c.score = 1.9f * c.personal + local_prior * (.46f * sqrtf(rel) + 1.25f * sqrtf(affinity) +
                                                     .12f * log1pf(c.co_msg));
    }
    int count = min(k, int(candidates.size()));
    auto cmp = [&](const Candidate &a, const Candidate &b) {
        return tie(a.score, items[a.id].raw) > tie(b.score, items[b.id].raw);
    };
    partial_sort(candidates.begin(), candidates.begin() + count, candidates.end(), cmp);
    out.meta.insert(out.meta.end(), {q.pos, int(q.truth.size()), count});
    for (int r = 0; r < count; r++) {
        auto &c = candidates[r];
        auto &it = items[c.id];
        const auto &p = prefs[it.loc];
        bool known = c.self >= 0;
        const Visit blank = {-1, -NEVER, -NEVER};
        auto &v = known ? visits[c.self] : blank;
        float feature[] = {c.score,
                           float(r + 1),
                           c.personal,
                           c.knn,
                           float(it.loc == anchor.loc),
                           float(p.n) / max(1, size),
                           float(p.msg),
                           float(p.fav),
                           hours(p.last),
                           float(known),
                           float(v.views),
                           float(v.recent),
                           float(v.liked()),
                           hours(v.last),
                           hours(v.first),
                           (v.last - v.first) / 3600.f,
                           hours(v.fav),
                           float(v.dwell),
                           float(c.rank),
                           known ? float(abs(q.t - v.last)) : -1.f,
                           float(v.last > q.t),
                           float(v.last >= q.t - 1800),
                           float(it.users),
                           float(it.views),
                           float(it.likes),
                           float(it.contacts),
                           (it.contacts + 1.f) / (it.users + 25.f),
                           (it.likes + 1.f) / (it.users + 12.f),
                           float(it.views) / (it.users + 1.f),
                           float(it.u1),
                           float(it.u6),
                           float(it.u24),
                           float(it.u72),
                           float(it.f24),
                           float(it.m6),
                           float(it.m24),
                           float(it.m72),
                           (it.m24 + .5f) / (it.u24 + 12.f),
                           it.u24 / (it.users + 1.f),
                           (it.u6 + 1.f) / (it.u72 + 4.f),
                           it.users ? hours(it.first) : -1.f,
                           hours(it.last),
                           hours(it.last_msg),
                           it.trend,
                           it.trend / (peak + 1.f),
                           (it.users + 1.f) / (anchor.users + 1.f),
                           it.users && anchor.users ? (it.first - anchor.first) / 3600.f : 0.f,
                           float(c.co),
                           float(c.co_msg),
                           float(c.co_fav),
                           c.mass,
                           c.msg,
                           c.fav,
                           c.msg / (c.mass + .01f),
                           c.top,
                           c.best,
                           c.close,
                           float(c.near),
                           float(c.after),
                           float(c.from_anchor),
                           float(c.anchor_msg),
                           c.anchor_mass,
                           c.anchor_mass / (c.mass + .01f),
                           float(size),
                           float(nmsg),
                           float(nfav),
                           float(recent),
                           hours(q.t),
                           float(anchor.users),
                           float(anchor.likes),
                           float(anchor_contact),
                           float(anchor_like),
                           float(popular.size()),
                           float(category)};
        if (sizeof(feature) / sizeof(float) != names.size())
            throw logic_error("Feature name mismatch");
        out.features.insert(out.features.end(), begin(feature), end(feature));
        out.ids.push_back(it.raw);
        out.labels.push_back(binary_search(q.truth.begin(), q.truth.end(), it.raw));
    }
    for (auto &c : candidates)
        cand_at[c.id] = -1;
    for (int j = me.first; j < me.end; j++)
        cand_at[visits[j].item] = -1;
    cand_at[q.anchor] = -1;
}

template <class T> py::array_t<T> as_array(vector<T> &v, int width) {
    py::array_t<T> a({int(v.size() / width), width});
    if (!v.empty())
        memcpy(a.mutable_data(), v.data(), v.size() * sizeof(T));
    return a;
}
py::tuple make_candidates(Matrix history, Matrix catalog, Matrix requests, int cutoff, int category,
                   int k) {
    if (history.ndim() != 2 || history.shape(1) != 5 || catalog.ndim() != 2 ||
        catalog.shape(1) != 2 || requests.ndim() != 2 || requests.shape(1) != 4 || k < 1 ||
        cutoff > 0)
        throw invalid_argument("Invalid inputs");
    Output out;
    {
        py::gil_scoped_release release;
        Market market;
        market.index(history, catalog, requests, cutoff, cutoff < 0);
        out.features.reserve(market.queries.size() * k * names.size());
        for (auto &q : market.queries)
            market.recommend(q, k, category, out);
    }
    return py::make_tuple(as_array(out.features, names.size()), as_array(out.ids, 1),
                          as_array(out.labels, 1), as_array(out.meta, 3));
}
PYBIND11_MODULE(i2i, m) {
    m.def("generate", &make_candidates);
    m.attr("features") = py::cast(names);
}
