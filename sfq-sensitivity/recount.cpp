// Independent integer recount for the published design. Requires C++17.
// Direct levels in centiseconds, tenths of a percent, tenths of a prompt,
// tenths of a ticket, then five residual percentages. Columns follow the paper.
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
using V = std::array<int,5>;
using Histogram = std::map<std::string,long long>;
using Hist = std::array<Histogram,3>;
constexpr int x[5][9] = {
  { 82,20, 3,128,95,95,95,100,100},  // P
  {132,25, 7,138,60,70,80, 90, 90},  // M
  {102,23, 5,136,80,85,90, 70, 85},  // D
  {162,26, 9,143,30,40,60, 50, 30},  // K
  {182,28,11,148,20,30,50, 40, 20}   // C
};
std::string order(const V& w,const V& p,int n) {
    std::array<std::pair<std::int64_t,char>,5> a;
    for (int i=0;i<5;i++) {
        const auto& z=x[i];
        std::int64_t s = 150LL*(z[0]-20)*w[0] + 735LL*z[1]*w[1]
                        +4900LL*z[2]*w[2]+735LL*z[3]*w[3];
        s*=n;
        for (int j=0;j<5;j++) s+=1470LL*w[4]*p[j]*z[4+j];
        a[i]={s,"PMDKC"[i]};
    }
    std::sort(a.begin(),a.end());
    std::string out;
    for (int i=0;i<5;i++) {
        if (i && a[i].first==a[i-1].first) throw std::runtime_error("unexpected tie");
        out+=a[i].second;
    }
    return out;
}
void print(const Hist& h) {
    for(int arm=0;arm<3;arm++)
        for (const auto& row:h[arm]) std::cout<<arm<<" "<<row.first<<" "<<row.second<<"\n";
    std::cout<<"end\n";
}
int main() {
    V w0={4,4,4,4,4}, p0={6,5,3,3,3};
    std::vector<V> grid;
    for(int i=1;i<=16;i++) for(int j=1;i+j<=17;j++)
        for(int k=1;i+j+k<=18;k++) for(int l=1;i+j+k+l<=19;l++)
            grid.push_back({i,j,k,l,20-i-j-k-l});
    Hist g,r;
    for(auto w:grid) {
        ++g[0][order(w,p0,20)];
        ++g[1][order(w0,w,20)];
        for(auto p:grid) ++g[2][order(w,p,20)];
    }
    print(g);
    for(int& v:w0) v*=50;
    for(int& v:p0) v*=50;
    for(int i=0;i<16384;i++) {
        V w,p;
        for(int& v:w) if(!(std::cin>>v)) return 1;
        for(int& v:p) if(!(std::cin>>v)) return 1;
        std::array<std::string,3> orders={order(w,p0,1000),order(w0,p,1000),order(w,p,1000)};
        for(int arm=0;arm<3;arm++) {
            ++r[arm][orders[arm]];
            std::cout<<orders[arm]<<(arm==2?'\n':' ');
        }
    }
    print(r);
}
