#include "linear_system/klu/klu.h"
#include "linear_system/common/ordering.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <map>
#include <set>
#include <functional>
#include <queue>
#include <vector>

namespace klu {

namespace {

void validate_matrix(const SparseCSC<int>& a) {
    if (a.n < 0) throw std::invalid_argument("KLU: negative matrix dimension");
    if (a.n == 0 && a.Ap.empty() && a.Ai.empty() && a.Ax.empty()) return;
    if (a.Ap.size() != static_cast<size_t>(a.n) + 1 || a.Ap.front() != 0)
        throw std::invalid_argument("KLU: invalid CSC column pointers");
    if (a.Ap.back() < 0 || static_cast<size_t>(a.Ap.back()) != a.Ai.size() ||
        a.Ai.size() != a.Ax.size())
        throw std::invalid_argument("KLU: CSC storage sizes do not match");
    for (size_t j = 1; j < a.Ap.size(); ++j)
        if (a.Ap[j] < a.Ap[j-1]) throw std::invalid_argument("KLU: nonmonotone CSC pointers");
    for (int row : a.Ai)
        if (row < 0 || row >= a.n) throw std::invalid_argument("KLU: CSC row index out of range");
    if (!std::all_of(a.Ax.begin(), a.Ax.end(), [](double v) { return std::isfinite(v); }))
        throw std::invalid_argument("KLU: matrix entries must be finite");
}

// Dense pivoted LU backend: strict L is stored by row and U by column.
struct LUResult {
    std::vector<int> Li;
    std::vector<double> Lx;
    std::vector<int> Lp;
    std::vector<int> Ui;
    std::vector<double> Ux;
    std::vector<int> Up;
    std::vector<double> Udiag;
    int lnz;
    int unz;
    std::vector<int> permutation;
    std::vector<double> row_scale;
};

LUResult lu_factorize_dense(int n,
    const std::vector<std::vector<std::pair<int, double>>>& col_entries, double tolerance, int scaling) {
    LUResult result;
    result.lnz = result.unz = 0;
    result.permutation.resize(n);
    std::iota(result.permutation.begin(), result.permutation.end(), 0);
    std::vector<std::vector<double>> a(n, std::vector<double>(n, 0.));
    for (int j = 0; j < n; ++j)
        for (const auto& [i, value] : col_entries[j]) {
            if (!std::isfinite(value)) throw std::invalid_argument("KLU: matrix entries must be finite");
            a[i][j] += value;
            if (!std::isfinite(a[i][j])) throw std::runtime_error("KLU: entry sum overflow");
        }
    result.row_scale.assign(n, 1.);
    if (scaling != 0) {
        for (int i = 0; i < n; ++i) {
            long double norm = 0.;
            for (double value : a[i]) {
                if (scaling == 1) norm += std::abs(static_cast<long double>(value));
                else norm = std::max(norm, std::abs(static_cast<long double>(value)));
            }
            if (norm > 0.) result.row_scale[i] = static_cast<double>(
                std::min(norm, static_cast<long double>(std::numeric_limits<double>::max())));
            for (double& value : a[i]) value /= result.row_scale[i];
        }
    }
    // Threshold partial pivoting. Swap entire rows, including previously
    // computed L multipliers, so P*A = L*U uses one final row permutation.
    for (int j = 0; j < n; ++j) {
        int pivot = j;
        double largest = 0.;
        for (int i = j; i < n; ++i) {
            if (!std::isfinite(a[i][j])) throw std::runtime_error("KLU: nonfinite pivot column");
            if (std::abs(a[i][j]) > largest) { largest = std::abs(a[i][j]); pivot = i; }
        }
        if (largest == 0.) throw std::runtime_error("KLU: singular matrix");
        if (a[j][j] != 0. && std::abs(a[j][j]) / largest >= tolerance) pivot = j;
        if (pivot != j) {
            std::swap(a[j], a[pivot]);
            std::swap(result.permutation[j], result.permutation[pivot]);
        }
        for (int i = j + 1; i < n; ++i) {
            a[i][j] /= a[j][j];
            for (int k = j + 1; k < n; ++k)
                a[i][k] = std::fma(-a[i][j], a[j][k], a[i][k]);
        }
    }
    result.Lp = {0}; result.Up = {0};
    for (int j = 0; j < n; ++j) {
        // Preserve all nonzero entries; absolute drop thresholds destroy
        // otherwise well-conditioned systems expressed in small units.
        for (int i = 0; i < j; ++i)
            if (a[j][i] != 0.) { result.Li.push_back(i); result.Lx.push_back(a[j][i]); }
        for (int i = 0; i <= j; ++i)
            if (a[i][j] != 0.) { result.Ui.push_back(i); result.Ux.push_back(a[i][j]); }
        result.Lp.push_back(static_cast<int>(result.Li.size()));
        result.Up.push_back(static_cast<int>(result.Ui.size()));
        result.Udiag.push_back(a[j][j]);
    }
    result.lnz = static_cast<int>(result.Li.size());
    result.unz = static_cast<int>(result.Ui.size());
    return result;
}

// Sparse row elimination with column incidence sets. No n-by-n allocation.
LUResult lu_factorize_sparse(int n,
    const std::vector<std::vector<std::pair<int,double>>>& columns, double tolerance, int scaling) {
    LUResult result;
    result.lnz = result.unz = 0;
    result.permutation.resize(n);
    std::iota(result.permutation.begin(), result.permutation.end(), 0);
    std::vector<std::map<int,double>> rows(n);
    std::vector<std::set<int>> column_rows(n);
    for (int j=0;j<n;++j) for (const auto& [i,value] : columns[j]) {
        rows[i][j] += value;
        if (!std::isfinite(rows[i][j])) throw std::runtime_error("KLU: entry sum overflow");
    }
    result.row_scale.assign(n,1.);
    for (int i=0;i<n;++i) {
        long double norm=0.;
        for(const auto& [j,value] : rows[i]) {
            if(scaling==1) norm+=std::abs(static_cast<long double>(value));
            else if(scaling==2) norm=std::max(norm,std::abs(static_cast<long double>(value)));
        }
        if(norm>0.) result.row_scale[i]=static_cast<double>(std::min(norm,
            static_cast<long double>(std::numeric_limits<double>::max())));
        for(auto it=rows[i].begin();it!=rows[i].end();) {
            it->second/=result.row_scale[i];
            if(it->second==0.) it=rows[i].erase(it);
            else { column_rows[it->first].insert(i); ++it; }
        }
    }
    for(int j=0;j<n;++j) {
        int pivot=j;
        double largest=0.;
        for(auto it=column_rows[j].lower_bound(j);it!=column_rows[j].end();++it) {
            const double value=std::abs(rows[*it].at(j));
            if(value>largest) {largest=value;pivot=*it;}
        }
        if(largest==0.) throw std::runtime_error("KLU: singular matrix");
        const auto diagonal=rows[j].find(j);
        if(diagonal!=rows[j].end() && std::abs(diagonal->second)/largest>=tolerance) pivot=j;
        if(pivot!=j) {
            // Remove old incidence for these two rows, swap all multipliers,
            // and restore incidence only for columns still awaiting elimination.
            for(int row : {j,pivot}) for(const auto& [k,value] : rows[row])
                if(k>=j) column_rows[k].erase(row);
            rows[j].swap(rows[pivot]);
            std::swap(result.permutation[j],result.permutation[pivot]);
            for(int row : {j,pivot}) for(const auto& [k,value] : rows[row])
                if(k>=j) column_rows[k].insert(row);
        }
        const double d=rows[j].at(j);
        const std::vector<int> affected(column_rows[j].upper_bound(j),column_rows[j].end());
        for(int i : affected) {
            const double multiplier=rows[i].at(j)/d;
            if(!std::isfinite(multiplier)) throw std::runtime_error("KLU: nonfinite multiplier");
            if(multiplier==0.) rows[i].erase(j);
            else rows[i][j]=multiplier;
            for(auto entry=rows[j].upper_bound(j);entry!=rows[j].end();++entry) {
                const int k=entry->first;
                auto target=rows[i].find(k);
                const double previous=target==rows[i].end()?0.:target->second;
                const double value=std::fma(-multiplier,entry->second,previous);
                if(!std::isfinite(value)) throw std::runtime_error("KLU: nonfinite elimination update");
                if(value==0.) {
                    if(target!=rows[i].end()) rows[i].erase(target);
                    column_rows[k].erase(i);
                } else {
                    rows[i][k]=value;
                    column_rows[k].insert(i);
                }
            }
        }
        column_rows[j].clear();
    }
    std::vector<std::vector<std::pair<int,double>>> upper(n);
    result.Lp={0}; result.Up={0};
    for(int i=0;i<n;++i) {
        for(const auto& [j,value] : rows[i]) {
            if(j<i) {result.Li.push_back(j);result.Lx.push_back(value);}
            else upper[j].push_back({i,value});
        }
        result.Lp.push_back(static_cast<int>(result.Li.size()));
        result.Udiag.push_back(rows[i].at(i));
    }
    for(int j=0;j<n;++j) {
        for(const auto& [i,value] : upper[j]) {result.Ui.push_back(i);result.Ux.push_back(value);}
        result.Up.push_back(static_cast<int>(result.Ui.size()));
    }
    result.lnz=static_cast<int>(result.Li.size());
    result.unz=static_cast<int>(result.Ui.size());
    return result;
}

LUResult lu_factorize_simple(int n,
    const std::vector<std::vector<std::pair<int,double>>>& columns, double tolerance, int scaling) {
    size_t entries=0;
    for(const auto& column : columns) entries+=column.size();
    // Retain the contiguous kernel for dense input; sparse input tracks fill
    // explicitly and allocates storage proportional to the evolving factors.
    if(static_cast<long double>(entries) > .25L*n*n)
        return lu_factorize_dense(n,columns,tolerance,scaling);
    return lu_factorize_sparse(n,columns,tolerance,scaling);
}

} // namespace

Solver::Solver() : tol_(0.01), scale_(2) {}

SymbolicResult Solver::analyze(const SparseCSC<int>& A) {
    validate_matrix(A);
    SymbolicResult sym;
    sym.n = A.n;
    
    auto btf=decompose_btf(A);
    sym.nblocks=btf.nblocks;
    auto P=btf.P, Q=btf.Q, R=btf.R;
    std::vector<int> position(A.n);
    for(int j=0;j<A.n;++j) position[Q[j]]=j;
    for(int block=0;block<sym.nblocks;++block) {
        const int begin=R[block], end=R[block+1], size=end-begin;
        if(size<=1) continue;
        CSR pattern; pattern.n=size; pattern.indptr={0};
        bool narrow_band=true;
        for(int j=begin;j<end;++j) {
            const int original=Q[j];
            for(int p=A.Ap[original];p<A.Ap[original+1];++p) {
                int row=position[A.Ai[p]];
                if(row>=begin && row<end) {
                    pattern.indices.push_back(row-begin);
                    if(std::abs(row-j)>1) narrow_band=false;
                }
            }
            pattern.indptr.push_back(static_cast<int>(pattern.indices.size()));
        }
        if(narrow_band || static_cast<long double>(pattern.indices.size())>.25L*size*size) continue;
        AMDReorderingArray amd;
        auto order=amd.amd_order(pattern,true);
        std::vector<int> members(Q.begin()+begin,Q.begin()+end);
        for(int j=0;j<size;++j) Q[begin+j]=members[order[j]];
    }
    P = Q; // symmetric structural ordering precedes numeric row pivoting
    sym.P = std::move(P);
    sym.Q = std::move(Q);
    sym.R = std::move(R);
    
    // Compute inverses
    sym.Pinv.assign(A.n, -1);
    sym.Qinv.assign(A.n, -1);
    for (int i = 0; i < A.n; ++i) {
        sym.Pinv[static_cast<size_t>(sym.P[static_cast<size_t>(i)])] = i;
        sym.Qinv[static_cast<size_t>(sym.Q[static_cast<size_t>(i)])] = i;
    }
    
    // Compute symbolic L patterns and etree
    sym.etree.assign(A.n, -1);
    
    // Compute Lp and Lnz (simplified symbolic analysis)
    sym.Lp.assign(A.n + 1, 0);
    sym.Lnz.assign(A.n, 0);
    
    return sym;
}

NumericResult Solver::factorize(const SparseCSC<int>& A, const SymbolicResult& sym) {
    validate_matrix(A);
    if (sym.n != A.n) throw std::invalid_argument("KLU: symbolic dimension mismatch");
    if (sym.Q.size()!=static_cast<size_t>(A.n))
        throw std::invalid_argument("KLU: invalid symbolic column permutation");
    std::vector<bool> seen(A.n,false);
    for(int column : sym.Q) {
        if(column<0 || column>=A.n || seen[column])
            throw std::invalid_argument("KLU: invalid symbolic column permutation");
        seen[column]=true;
    }
    NumericResult num;
    num.n = A.n;
    num.nblocks = sym.nblocks;
    num.Qnum = sym.Q;
    std::vector<int> original_to_ordered(A.n);
    for(int j=0;j<A.n;++j) original_to_ordered[sym.Q[j]]=j;

    // Gather original columns according to the symbolic fill-reducing order.
    std::vector<std::vector<std::pair<int,double>>> col_entries(A.n);
    for(int j=0;j<A.n;++j) {
        const int original=sym.Q[j];
        for(int p=A.Ap[original];p<A.Ap[original+1];++p)
            col_entries[j].push_back({original_to_ordered[A.Ai[p]],A.Ax[p]});
    }

    // Factorize
    LUResult lu = lu_factorize_simple(A.n, col_entries, tol_, scale_);
    
    num.lnz = lu.lnz;
    num.unz = lu.unz;
    
    num.Lip.assign(2, 0);
    num.Lip[1] = lu.lnz;
    num.Uip.assign(2, 0);
    num.Uip[1] = lu.unz;
    
    num.Lp = std::move(lu.Lp);
    num.Up = std::move(lu.Up);
    num.Li = std::move(lu.Li);
    num.Lx = std::move(lu.Lx);
    num.Ui = std::move(lu.Ui);
    num.Ux = std::move(lu.Ux);
    num.Udiag = std::move(lu.Udiag);
    num.row_scale.resize(A.n);
    for(int j=0;j<A.n;++j) num.row_scale[sym.Q[j]]=lu.row_scale[j];
    
    num.Llen.assign(A.n, 0);
    num.Ulen.assign(A.n, 0);
    num.Pnum.resize(A.n);
    for(int j=0;j<A.n;++j) num.Pnum[j]=sym.Q[lu.permutation[j]];
    num.Pinv.assign(A.n, 0);
    for (int i = 0; i < A.n; ++i) {
        num.Pinv[static_cast<size_t>(num.Pnum[i])] = i;
        num.Llen[i] = num.Lp[i+1] - num.Lp[i];
        num.Ulen[i] = num.Up[i+1] - num.Up[i];
    }
    
    return num;
}

std::vector<double> Solver::solve(const NumericResult& num, const std::vector<double>& b) const {
    if (static_cast<int>(b.size()) != num.n) {
        throw std::runtime_error("KLU: b dimension mismatch");
    }
    
    if (!std::all_of(b.begin(), b.end(), [](double value) { return std::isfinite(value); }))
        throw std::invalid_argument("KLU: rhs must be finite");
    std::vector<double> x = b;
    
    // Apply row permutation
    std::vector<double> xp(num.n);
    for (int i = 0; i < num.n; ++i) {
        int pi = num.Pnum[static_cast<size_t>(i)];
        xp[static_cast<size_t>(i)] = x[static_cast<size_t>(pi)] / num.row_scale[pi];
    }
    
    // Solve L y = xp (forward substitution)
    // L has unit diagonal, which is not stored in Li/Lx
    for (int j = 0; j < num.n; ++j) {
        for (int p = static_cast<int>(num.Lp[static_cast<size_t>(j)]); 
             p < static_cast<int>(num.Lp[static_cast<size_t>(j + 1)]); ++p) {
            int i = num.Li[static_cast<size_t>(p)];
            if (i < j) {
                xp[static_cast<size_t>(j)] -= num.Lx[static_cast<size_t>(p)] * xp[static_cast<size_t>(i)];
            }
        }
    }
    
    // U is CSC: divide the current unknown, then scatter its contribution
    // into earlier rows. Each stored entry is visited once, with no searches.
    for (int j = num.n - 1; j >= 0; --j) {
        const double diagonal = num.Udiag[static_cast<size_t>(j)];
        if (diagonal == 0. || !std::isfinite(diagonal))
            throw std::runtime_error("KLU: U is singular");
        xp[static_cast<size_t>(j)] /= diagonal;
        for (int p = num.Up[j]; p < num.Up[j + 1]; ++p) {
            const int i = num.Ui[p];
            if (i < j)
                xp[static_cast<size_t>(i)] = std::fma(-num.Ux[p], xp[j], xp[i]);
        }
    }

    if (!std::all_of(xp.begin(), xp.end(), [](double value) { return std::isfinite(value); }))
        throw std::runtime_error("KLU: nonfinite solution");
    std::vector<double> result(num.n);
    for(int j=0;j<num.n;++j) result[num.Qnum[j]]=xp[j];
    return result;
}

std::vector<double> Solver::tsolve(const NumericResult& num, const std::vector<double>& b) const {
    if (static_cast<int>(b.size()) != num.n)
        throw std::invalid_argument("KLU: b dimension mismatch");
    if (!std::all_of(b.begin(), b.end(), [](double value) { return std::isfinite(value); }))
        throw std::invalid_argument("KLU: rhs must be finite");
    std::vector<double> x(num.n);
    for(int j=0;j<num.n;++j) x[j]=b[num.Qnum[j]];
    // U is CSC: column j supplies row j of U^T.
    for (int j = 0; j < num.n; ++j) {
        double diagonal = 0.;
        for (int p = num.Up[j]; p < num.Up[j + 1]; ++p) {
            const int i = num.Ui[p];
            if (i < j) x[j] = std::fma(-num.Ux[p], x[i], x[j]);
            else if (i == j) diagonal = num.Ux[p];
        }
        if (diagonal == 0. || !std::isfinite(diagonal))
            throw std::runtime_error("KLU: U is singular or nonfinite");
        x[j] /= diagonal;
    }
    // This factorizer stores strict L entries by ROW. A reverse row sweep
    // scatters the unit-upper L^T substitution to earlier components.
    for (int j = num.n - 1; j >= 0; --j)
        for (int p = num.Lp[j]; p < num.Lp[j + 1]; ++p)
            if (num.Li[p] < j)
                x[num.Li[p]] = std::fma(-num.Lx[p], x[j], x[num.Li[p]]);
    // P*R^-1*A*Q = L*U: gather Q^T*b above, undo P and R below.
    std::vector<double> result(num.n);
    for (int i = 0; i < num.n; ++i)
        result[num.Pnum[i]] = x[i] / num.row_scale[num.Pnum[i]];
    if (!std::all_of(result.begin(), result.end(), [](double value) { return std::isfinite(value); }))
        throw std::runtime_error("KLU: nonfinite solution");
    return result;
}

std::vector<double> Solver::solveRefined(const SparseCSC<int>& A, const NumericResult& num,
    const std::vector<double>& b, int steps, bool transpose) const {
    validate_matrix(A);
    if(steps<0 || A.n!=num.n) throw std::invalid_argument("KLU: invalid refinement steps or matrix dimension");
    auto x=transpose?tsolve(num,b):solve(num,b);
    auto residual=[&](const std::vector<double>& point) {
        std::vector<long double> wide(b.begin(),b.end()), denominator(A.n);
        for(int i=0;i<A.n;++i) denominator[i]=std::abs(static_cast<long double>(b[i]));
        for(int j=0;j<A.n;++j) for(int p=A.Ap[j];p<A.Ap[j+1];++p) {
            const int row=transpose?j:A.Ai[p], col=transpose?A.Ai[p]:j;
            const long double term=static_cast<long double>(A.Ax[p])*point[col];
            wide[row]-=term;
            denominator[row]+=std::abs(term);
        }
        std::vector<double> rhs(A.n);
        long double error=0.;
        for(int i=0;i<A.n;++i) {
            rhs[i]=static_cast<double>(wide[i]);
            if(!std::isfinite(rhs[i])) return std::make_pair(rhs,std::numeric_limits<long double>::infinity());
            const long double relative=denominator[i]>0.?std::abs(wide[i])/denominator[i]:0.;
            error=std::max(error,relative);
        }
        return std::make_pair(rhs,error);
    };
    if(steps==0) return x;
    auto best=residual(x);
    for(int iteration=0;iteration<steps && best.second>0. && std::isfinite(best.second);++iteration) {
        std::vector<double> correction;
        try { correction=transpose?tsolve(num,best.first):solve(num,best.first); }
        catch(const std::runtime_error&) { break; }
        auto candidate=x;
        for(int i=0;i<A.n;++i) candidate[i]+=correction[i];
        if(!std::all_of(candidate.begin(),candidate.end(),[](double value){return std::isfinite(value);})) break;
        auto next=residual(candidate);
        if(!(next.second<best.second)) break;
        x.swap(candidate); best=std::move(next);
    }
    return x;
}

BTFResult Solver::decompose_btf(const SparseCSC<int>& A) const {
    const int n=A.n;
    std::vector<std::vector<int>> graph(n), reverse(n);
    for(int j=0;j<n;++j) for(int p=A.Ap[j];p<A.Ap[j+1];++p) {
        const int i=A.Ai[p];
        if(i!=j) {graph[i].push_back(j);reverse[j].push_back(i);}
    }
    // Iterative Kosaraju avoids recursion depth proportional to matrix size.
    std::vector<bool> visited(n,false);
    std::vector<int> finish;
    for(int root=0;root<n;++root) {
        if(visited[root]) continue;
        visited[root]=true;
        std::vector<std::pair<int,size_t>> stack{{root,0}};
        while(!stack.empty()) {
            const int node=stack.back().first;
            auto& next=stack.back().second;
            if(next<graph[node].size()) {
                const int child=graph[node][next++];
                if(!visited[child]) {visited[child]=true;stack.push_back({child,0});}
            } else {finish.push_back(node);stack.pop_back();}
        }
    }
    std::vector<int> component(n,-1);
    std::vector<std::vector<int>> members;
    for(auto it=finish.rbegin();it!=finish.rend();++it) {
        if(component[*it]>=0) continue;
        const int id=static_cast<int>(members.size());
        members.emplace_back();
        std::vector<int> stack{*it}; component[*it]=id;
        while(!stack.empty()) {
            const int node=stack.back();stack.pop_back();members[id].push_back(node);
            for(int child:reverse[node]) if(component[child]<0) {component[child]=id;stack.push_back(child);}
        }
        std::sort(members[id].begin(),members[id].end());
    }
    const int count=static_cast<int>(members.size());
    std::vector<std::set<int>> dag(count);
    std::vector<int> indegree(count,0);
    for(int i=0;i<n;++i) for(int j:graph[i])
        if(component[i]!=component[j] && dag[component[i]].insert(component[j]).second)
            ++indegree[component[j]];
    std::priority_queue<std::pair<int,int>,std::vector<std::pair<int,int>>,
                        std::greater<std::pair<int,int>>> ready;
    for(int id=0;id<count;++id) if(indegree[id]==0) ready.push({members[id].front(),id});
    BTFResult result;
    result.nblocks=count;result.R={0};result.block_of_row.resize(n);
    while(!ready.empty()) {
        const int id=ready.top().second;ready.pop();
        const int block=static_cast<int>(result.R.size())-1;
        for(int node:members[id]) {result.Q.push_back(node);result.block_of_row[node]=block;}
        result.R.push_back(static_cast<int>(result.Q.size()));
        for(int child:dag[id]) if(--indegree[child]==0) ready.push({members[child].front(),child});
    }
    result.P=result.Q;
    return result;
}

std::vector<int> Solver::amd_block(const SparseCSC<int>& A, int block_start, int block_end) const {
    int block_size = block_end - block_start;
    std::vector<std::pair<int, int>> edges;
    
    for (int j = 0; j < block_size; ++j) {
        int orig_j = block_start + j;
        for (int p = static_cast<int>(A.Ap[static_cast<size_t>(orig_j)]); 
             p < static_cast<int>(A.Ap[static_cast<size_t>(orig_j + 1)]); ++p) {
            int orig_i = A.Ai[static_cast<size_t>(p)];
            if (orig_i >= block_start && orig_i < block_end) {
                int local_i = orig_i - block_start;
                int local_j = orig_j - block_start;
                if (local_i <= local_j) {
                    edges.push_back({std::min(local_i, local_j), std::max(local_i, local_j)});
                }
            }
        }
    }
    
    return linsys::amd_ordering(block_size, edges);
}

NumericResult Solver::factorize_block(const SparseCSC<int>& A, int block_start, int block_end,
                                      const std::vector<int>& block_perm) {
    // Simplified: just call the main factorize
    SymbolicResult sym = analyze(A);
    return factorize(A, sym);
}

} // namespace klu
