struct Pulse {
    int m10=0,prev10=0,h3=0,f3=0,c3=0,w=0,mw=0,lastfav=-NEVER,late=0;
    int today=0,prevday=0,new24=0,weekhour=0,weekmsg=0,inst=0,fast=0;
    unsigned dates=0,mdates=0;
    float quality=0;
    void observe(const Visit &v,int nmsg) {
        m10+=v.last>=-600;
        prev10+=v.last>=-1200&&v.last< -600;
        h3+=v.last>=-3*H; f3+=v.fav>=-3*H; c3+=v.msg>=-3*H;
        w+=v.last>=-7*D; mw+=v.msg>=-7*D;
        lastfav=max(lastfav,v.fav);
        late+=v.contacted()&&v.liked()&&v.msg-v.fav>600;
        today+=v.first>=-D;
        prevday+=v.first>=-2*D&&v.first< -D;
        new24+=v.first>=-D&&v.contacted();
        weekhour+=(-v.last%D)<3*H;
        weekmsg+=v.contacted()&&(-v.msg%D)<3*H;
        dates|=1u<<min(31,(-v.last)/D);
        if(v.contacted()) {
            mdates|=1u<<min(31,(-v.msg)/D);
            quality+=1.f/max(1,nmsg);
            inst+=v.msg==v.first;
            fast+=v.msg-v.first<30;
        }
    }
};
