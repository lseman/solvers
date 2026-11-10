#include <cstdlib>
#include <cstdio>
#include <source_location>
#include <random>
#include "ipm/sparse_solver.h"
#include "ipm/homogeneous_scalars.h"

void checkSparsePivotSupports() {
    Eigen::Matrix< double,7,7 > original = Eigen::Matrix< double,7,7 >::Zero();
    for (int j = 0; j < 4; ++j) original(j,j)=-0x1p-10;
    original(3,3)=-1.;
    for (int i = 4; i < 7; ++i) original(i,i)=0x1p-20;
    original(0,4)=original(4,0)=1.;
    original(1,5)=original(5,1)=1.;
    original(2,6)=original(6,2)=1.;
    original(0,5)=original(5,0)=.5;
    original(1,6)=original(6,1)=.25;
    std::mt19937 random(75);
    std::vector< int > order{0,1,2,3,4,5,6};
    bool saw_pair = false;
    for (int trial = 0; trial < 40; ++trial) {
        std::shuffle(order.begin(),order.end(),random);
        Eigen::Matrix< double,7,7 > matrix;
        Eigen::Matrix< double,7,1 > expected;
        for (int i = 0; i < 7; ++i) {
            expected[i]=(i-3)*.25;
            for (int j = 0; j < 7; ++j) matrix(i,j)=original(order[i],order[j]);
        }
        const Eigen::Matrix< double,7,1 > rhs=matrix*expected;
        for (int triangle : {-1,0,1}) {
            linsys::SparseCSC<> csc;
            csc.n=7; csc.Ap.push_back(0);
            for (int j = 0; j < 7; ++j) {
                for (int i = 0; i < 7; ++i)
                    if (matrix(i,j)!=0. && (triangle==0 || (triangle<0 ? i>=j : i<=j))) {
                        csc.Ai.push_back(i); csc.Ax.push_back(matrix(i,j));
                    }
                csc.Ap.push_back(csc.Ai.size());
            }
            ldlt::BunchKaufmanLDLT solver(csc);
            const auto solution=solver.solve(std::vector< double >(rhs.data(),rhs.data()+7));
            const auto& factors=solver.factors();
            if (factors.num_neg!=4 || factors.num_pos!=3 || factors.num_zero!=0)
                std::exit(EXIT_FAILURE);
            Eigen::Matrix< double,7,7 > L=Eigen::Matrix< double,7,7 >::Identity(),
                                       D=Eigen::Matrix< double,7,7 >::Zero(), permuted;
            for (int j = 0; j < 7; ++j) {
                if (std::abs(solution[j]-expected[j])>1e-10) std::exit(EXIT_FAILURE);
                for (int p = factors.Lp[j]; p < factors.Lp[j+1]; ++p)
                    L(factors.Li[p],j)=factors.Lx[p];
                for (int i = 0; i < 7; ++i) permuted(i,j)=matrix(factors.perm[i],factors.perm[j]);
            }
            int position=0;
            for (int j = 0; j < 7;) {
                if (factors.block_info[j]==2) {
                    saw_pair=true;
                    D(j,j)=factors.D[position++];
                    D(j,j+1)=D(j+1,j)=factors.D[position++];
                    D(j+1,j+1)=factors.D[position++]; j+=2;
                } else { D(j,j)=factors.D[position++]; ++j; }
            }
            if ((L*D*L.transpose()-permuted).cwiseAbs().maxCoeff()>1e-12)
                std::exit(EXIT_FAILURE);
        }
    }
    if (!saw_pair) std::exit(EXIT_FAILURE);
}

void checkHomogeneousScalars() {
    const Eigen::VectorXd empty, one=Eigen::VectorXd::Ones(1), zero=Eigen::VectorXd::Zero(1);
    const Eigen::VectorXi no_indices;
    auto require=[](bool valid) { if (!valid) std::abort(); };
    // The mixed Schur dot products lose the complete positive remainder here.
    require(ipm::homogeneous_schur_energy(one,one,zero,one,one,one,
        empty,no_indices,empty,.25,.5,1.)==2.75);
    Eigen::VectorXd x(2),s(2),rp(2),rd(1),dx(2),dy(1),theta(1),upper(1);
    Eigen::VectorXi indices(1);
    x<<1.,2.; s<<2.,6.; rp<<.5,.25; rd<<.125; dx<<2.,-1.; dy<<4.;
    theta<<.5; upper<<3.; indices<<1;
    require(ipm::homogeneous_schur_energy(x,s,rp,rd,dx,dy,theta,indices,upper,.25,.5,1.)==24.);
    const Eigen::VectorXd small=Eigen::VectorXd::Constant(1,0x1p-1000),
                          huge=Eigen::VectorXd::Constant(1,0x1p700);
    require(ipm::homogeneous_schur_energy(one,small,zero,empty,huge,empty,
        empty,no_indices,empty,0.,0.,1.)==0x1p400);
    Eigen::VectorXd cost(3),direction(3);
    cost<<1e200,1.,-1e200; direction.setOnes();
    require(ipm::homogeneous_gap(cost,direction,one,one,empty,empty,.5)==.5);
    cost<<std::numeric_limits<double>::max(),1.,std::numeric_limits<double>::max();
    direction<<std::numeric_limits<double>::max(),1.,-std::numeric_limits<double>::max();
    require(ipm::homogeneous_tau_direction(cost,direction,empty,empty,empty,empty,0.,0.,1.,2.)==.5);
    require(std::isnan(ipm::homogeneous_tau_direction(cost,direction,empty,empty,empty,empty,0.,0.,1.,0.)));
}

void checkPivotedFallback() {
    auto require=[](bool valid, const std::source_location where=std::source_location::current()) {
        if (!valid) { std::fprintf(stderr,"numerical invariant failed at line %u\n",where.line()); std::abort(); }
    };
    // Tiny off-diagonal pivots force primary static regularization to fail the
    // independent error gate, regardless of contraction/ISA choices.
    Eigen::Matrix2d dense; dense<<0.,1e-200,1e-200,0.;
    Eigen::SparseMatrix<double> matrix=dense.sparseView();
    Eigen::Vector2d rhs(2e-200,3e-200);
    for (auto kind : {SparseSolver::LDLT,SparseSolver::SUPERNOODAL,SparseSolver::FRONTAL}) {
        SparseSolver solver(kind);
        solver.factorizeMatrix(matrix);
        require(solver.info()==0);
        const Eigen::VectorXd point=solver.solve(rhs);
        require((point-Eigen::Vector2d(3.,2.)).norm()<1e-14);
        require(solver.fallbackFactorizations()==1);
        const auto count=solver.fallbackSolves();
        require((solver.solve(2.*rhs)-Eigen::Vector2d(6.,4.)).norm()<1e-14);
        require(solver.fallbackFactorizations()==1 && solver.fallbackSolves()>count);
        Eigen::Vector2d invalid=rhs; invalid[0]=std::numeric_limits<double>::infinity();
        require(!solver.solve(invalid).allFinite() && solver.info()!=0);
        require(solver.solve(rhs).allFinite() && solver.info()==0);
        matrix*=2.; solver.factorizeMatrix(matrix);
        require((solver.solve(rhs)-Eigen::Vector2d(1.5,1.)).norm()<1e-14);
        matrix*=.5;
        solver.reset(); require(solver.info()!=0 && solver.fallbackFactorizations()==0);
        solver.setSolverType(SparseSolver::LDLT);
        dense<<-2.,1.,1.,2.;
        rhs<<2.,3.;
        Eigen::SparseMatrix<double> changed=dense.sparseView();
        solver.factorizeMatrix(changed);
        require((changed*solver.solve(rhs)-rhs).norm()<1e-14);
        rhs<<2e-200,3e-200;
    }
}

void checkKktEquilibration() {
    auto require=[](bool valid, const std::source_location where=std::source_location::current()) {
        if (!valid) { std::fprintf(stderr,"equilibration invariant failed at line %u\n",where.line()); std::abort(); }
    };
    Eigen::Matrix2d dense;
    dense<<0x1p801,1.,1.,0x1p-799;
    Eigen::SparseMatrix<double> original=dense.sparseView();
    auto balanced=ipm::equilibrate_symmetric(original);
    require(balanced.exponents==std::vector<int>({-400,0}));
    require(balanced.matrix.nonZeros()==original.nonZeros());
    for (int col=0;col<original.outerSize();++col)
        for (Eigen::SparseMatrix<double>::InnerIterator it(original,col);it;++it)
            require(std::scalbn(balanced.matrix.coeff(it.row(),col),
                -balanced.exponents[it.row()]-balanced.exponents[col])==it.value());
    Eigen::Vector2d target(0x1p-400,0x1p400),rhs(3.*0x1p400,3.*0x1p-400);
    Eigen::SparseLU<Eigen::SparseMatrix<double>> lu;
    lu.compute(balanced.matrix);
    require(lu.info()==Eigen::Success);
    const Eigen::VectorXd point=ipm::solve_equilibrated(balanced.exponents,rhs,
        [&](const Eigen::VectorXd& value) -> Eigen::VectorXd { return lu.solve(value); });
    require(point.allFinite());
    require((point.array()/target.array()-1.).abs().maxCoeff()<1e-14);
    Eigen::VectorXd residual;
    require(ipm::linear_backward_error(original,rhs,point,residual)<1e-14);

    // Preserve even the smallest coupling when balancing would erase it.
    dense<<std::numeric_limits<double>::max(),std::numeric_limits<double>::denorm_min(),
           std::numeric_limits<double>::denorm_min(),1.;
    original=dense.sparseView();
    balanced=ipm::equilibrate_symmetric(original);
    require(balanced.exponents==std::vector<int>({0,0}));
    require((Eigen::MatrixXd(balanced.matrix).array()==dense.array()).all());

    // D*b overflows without a common RHS shift, though the mapped solution fits.
    Eigen::VectorXd huge=Eigen::VectorXd::Constant(1,0x1p1000);
    const Eigen::VectorXd recovered=ipm::solve_equilibrated(std::vector<int>{500},huge,
        [](const Eigen::VectorXd& value) -> Eigen::VectorXd {
            Eigen::VectorXd result(1); result[0]=std::scalbn(value[0],-1000); return result;
        });
    require(recovered[0]==huge[0]);

    // A finite scaled RHS is insufficient if a nonzero component was lost.
    bool called=false;
    rhs<<std::numeric_limits<double>::denorm_min(),1.;
    const Eigen::VectorXd rejected=ipm::solve_equilibrated(std::vector<int>{-511,0},rhs,
        [&](const Eigen::VectorXd& value) -> Eigen::VectorXd { called=true; return value; });
    require(!called && !rejected.allFinite());
}

// Fixed binary64 instance with an unrelated 1e60 solution component. A global
// norm hides inaccurate equations; the raw BK solve has backward error >1e-4.
int main() {
    checkSparsePivotSupports();
    checkHomogeneousScalars();
    checkPivotedFallback();
    checkKktEquilibration();
    const double entries[15] = {
        0x1.25c356a3746bap-11, 0x1.b628a497ec4adp-74, 0x1.10bbabbd1c97ep-21, -0x1.35f88ef7ff6a3p-59, 0.,
        0x1.aaf3f1f02c1eap+48, -0x1.42e34a9c15766p-45, 0x1.33ab18d9eead4p-4, 0x1.492e9abcf0cfep+94, 0.,
        0x1.968f6bd70241cp+39, 0x1.45632c029059ep+7, -0x1.10667e806b82cp-45, -0x1.acfb11731874dp-71, 0.};
    Eigen::SparseMatrix< double > A(3,5);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 5; ++j)
            if (entries[5*i+j] != 0.) A.insert(i,j) = entries[5*i+j];
    Eigen::VectorXd theta(5), regP = Eigen::VectorXd::Zero(5), regD(3), rhs(8);
    theta << 0x1.269f38a1155acp+3, 0x1.5a53b7c6b5447p-77, 0x1.87a8141c69c8ep+24,
             0x1.1b8402d06eecdp+55, 1.;
    regD << 0x1.20cf6cfcea2f4p+83, 0x1.2d0101926077ap-92, 0x1.9f615440fc43cp+5;
    rhs << -0x1.937146decb9fap+48, -0x1.ff9ce94054e46p+3, -0x1.5591942852746p+21,
           -0x1.36feca52ceb94p+94, -0x1.3e9e4e4c2f344p+199, -0x1.4ce9483895d95p+79,
           -0x1.9405b31107ff7p+94, -0x1.4f055adfd44b4p+40;
    std::vector< Eigen::Triplet< double > > triplets;
    for (int j = 0; j < 5; ++j) {
        triplets.emplace_back(j,j,-theta[j]);
        for (Eigen::SparseMatrix< double >::InnerIterator it(A,j); it; ++it) {
            triplets.emplace_back(j,5+it.row(),it.value());
            triplets.emplace_back(5+it.row(),j,it.value());
        }
    }
    for (int i = 0; i < 3; ++i) triplets.emplace_back(5+i,5+i,regD[i]);
    Eigen::SparseMatrix< double > K(8,8);
    K.setFromTriplets(triplets.begin(),triplets.end());
    SparseSolver wrapper(SparseSolver::QD_LDLT);
    wrapper.n=5; wrapper.m=3; wrapper.A=A; wrapper.S=K;
    wrapper.theta=theta; wrapper.regP=regP; wrapper.regD=regD;
    wrapper.factorizeMatrix(K);
    if (wrapper.info() != 0) return EXIT_FAILURE;
    const Eigen::VectorXd result = wrapper.solve(rhs);
    ipm::QDLDLT direct;
    direct.analyzePattern(A);
    const std::vector< double > th(theta.data(),theta.data()+5),
                               rp(regP.data(),regP.data()+5), rd(regD.data(),regD.data()+3),
                               b(rhs.data(),rhs.data()+8);
    direct.factorize(th,rp,rd);
    const auto raw = direct.solve(b);
    const auto refined = direct.solveWithRefinement(b,th,rp,rd);
    if (refined.second == 0 || !result.allFinite()) return EXIT_FAILURE;
    for (int i = 0; i < 8; ++i)
        if (result[i] != refined.first[i]) return EXIT_FAILURE;
    const Eigen::Matrix< long double,8,8 > dense = Eigen::MatrixXd(K).cast< long double >();
    auto error = [&](const std::vector< double >& point) {
        long double worst = 0.;
        for (int i = 0; i < 8; ++i) {
            long double residual=rhs[i], magnitude=std::abs(residual);
            for (int j = 0; j < 8; ++j) {
                const long double product=dense(i,j)*point[j];
                residual-=product; magnitude+=std::abs(product);
            }
            worst=std::max(worst,magnitude==0. ? 0.L : std::abs(residual)/magnitude);
        }
        return worst;
    };
    const long double before=error(raw), after=error(refined.first);
    if (!(before>1e-4 && after<before/1000 && after<1e-12)) return EXIT_FAILURE;
}
