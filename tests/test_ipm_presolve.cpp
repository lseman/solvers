#include <cstdlib>
#include <random>
#include "ipm/infeasibility_certificate.h"
#include "ipm/primal_validation.h"
#include "ipm/recession_certificate.h"
#include "ipm/row_activity.h"
#include "ipm/row_scaling.h"
#include "ipm/singleton_solution.h"
#include "ipm/standard_form.h"
#include "ipm/complementarity_gap.h"
#include "ipm/primal_refinement.h"
#include "ipm/regularization_schedule.h"
#include "ipm/parallel_rows.h"

void checkParallelRows() {
    const double inf=std::numeric_limits<double>::infinity(),eps=0x1p-52;
    Eigen::SparseMatrix<double> A(2,1);
    A.insert(0,0)=1.; A.insert(1,0)=1.+eps;
    Eigen::VectorXd b(2),sense=Eigen::VectorXd::Ones(2),lo(1),hi(1);
    lo<<-inf; hi<<inf; b<<1.-eps,1.;
    auto ray=ipm_presolve::parallel_row_certificate(A,b,sense);
    if (ray.size()!=2 || !ipm_presolve::verify_box_certificate(A,b,lo,hi,sense,ray))
        std::exit(EXIT_FAILURE);
    // The positive RHS margin is eps^2, below long-double product precision.
    ipm_presolve::detail::ExactProductSum margin;
    for (int i=0;i<2;++i) margin.add_product(b[i],ray[i]);
    if (margin.rounded()!=eps*eps) std::exit(EXIT_FAILURE);
    b<<1.,1.+eps;
    if (ipm_presolve::verify_box_certificate(A,b,lo,hi,sense,ray) ||
        ipm_presolve::parallel_row_certificate(A,b,sense).size()!=0) std::exit(EXIT_FAILURE);
    b<<1.+eps,1.;
    if (ipm_presolve::verify_box_certificate(A,b,lo,hi,sense,ray)) std::exit(EXIT_FAILURE);

    Eigen::Matrix<double,4,2> dense;
    dense<<1.,2., -3.,-6., 2.,4., -.5,-1.;
    A=dense.sparseView(); b.resize(4); sense.resize(4);
    b<<0.,-12.,4.,-.5; sense<<-1.,-1.,-1.,-1.;
    lo=Eigen::VectorXd::Constant(2,-inf); hi=Eigen::VectorXd::Constant(2,inf);
    ray=ipm_presolve::parallel_row_certificate(A,b,sense);
    if (ray.size()!=4 || !ipm_presolve::verify_box_certificate(A,b,lo,hi,sense,ray))
        std::exit(EXIT_FAILURE);
    // Changing the tight upper bound restores an overlapping interval.
    b[3]=-1.5;
    if (ipm_presolve::parallel_row_certificate(A,b,sense).size()!=0) std::exit(EXIT_FAILURE);
}

void checkRegularizationSchedule() {
    const std::array< double, 4 > required{1e-9,1e-9,1e-9,0.};
    ipm::RegularizationSchedule schedule;
    const double initial = schedule.floor();
    // A shrinking large primal/gap residual must not hide a stuck dual residual.
    for (int i = 0; i < 33; ++i) {
        const double floor = schedule.observe(
            {std::scalbn(1e12,-i),1e-3,std::scalbn(1e8,-i),0.},required);
        if (floor != (i < 32 ? initial : 0.1*initial)) std::exit(EXIT_FAILURE);
    }
    ipm::RegularizationSchedule satisfied;
    for (int i = 0; i < 100; ++i)
        if (satisfied.observe({std::scalbn(1.,-i),1e-12,std::scalbn(1.,-i),0.},required)
                != initial)
            std::exit(EXIT_FAILURE);
    // Unsatisfied original-coordinate recovery remains a separate condition.
    ipm::RegularizationSchedule recovery;
    for (int i = 0; i < 33; ++i) recovery.observe({1e-12,1e-12,1e-12,1.},required);
    if (recovery.floor() != 0.1*initial) std::exit(EXIT_FAILURE);
    for (int i = 0; i < 1000; ++i) recovery.observe({1e-12,1e-12,1e-12,1.},required);
    if (recovery.floor() != 1e-14) std::exit(EXIT_FAILURE);
}

void checkPrimalRefinement() {
    const double inf = std::numeric_limits< double >::infinity();
    Eigen::SparseMatrix< double, Eigen::RowMajor > A(1,2);
    A.insert(0,0)=0x1p40;
    Eigen::VectorXd b=Eigen::VectorXd::Zero(1), sense=Eigen::VectorXd::Ones(1),
                    lo(2), hi(2), x(2), c=Eigen::VectorXd::Zero(2);
    lo << -inf,1.; hi << inf,1.; x << 0x1p-50,1.;
    c[1]=1e300;
    const auto repaired=ipm_presolve::refine_primal(A,b,c,lo,hi,sense,x,1e-9);
    if (!repaired || (*repaired)[0] != 0. || (*repaired)[1] != 1. || x[0] != 0x1p-50)
        std::exit(EXIT_FAILURE);
    for (double coefficient : {std::numeric_limits< double >::denorm_min(),
                               std::numeric_limits< double >::max()}) {
        A.coeffRef(0,0)=coefficient; x[0]=.5;
        const auto extreme=ipm_presolve::refine_primal(A,b,c,lo,hi,sense,x,1e-9);
        if (!extreme || (*extreme)[0] != 0.) std::exit(EXIT_FAILURE);
    }
    A.coeffRef(0,0)=0x1p40;
    // A huge fixed objective must not hide a material movable-objective change.
    x[0]=1.; c[0]=1.;
    if (ipm_presolve::refine_primal(A,b,c,lo,hi,sense,x,1e-9))
        std::exit(EXIT_FAILURE);
    // A nonzero correction can stay within the objective accuracy budget.
    x[0]=0x1p-50;
    if (!ipm_presolve::refine_primal(A,b,c,lo,hi,sense,x,1e-9))
        std::exit(EXIT_FAILURE);
    lo[0]=1.; hi[0]=2.; x[0]=1.; c[0]=0.;
    if (ipm_presolve::refine_primal(A,b,c,lo,hi,sense,x,1e-9))
        std::exit(EXIT_FAILURE);
    // Conflicting rows must not be accepted after a sequence of projections.
    A.resize(2,1); A.insert(0,0)=1.; A.insert(1,0)=1.;
    b.resize(2); b << 0.,1.; sense=Eigen::VectorXd::Ones(2);
    lo=Eigen::VectorXd::Zero(1); hi=Eigen::VectorXd::Ones(1);
    x=Eigen::VectorXd::Constant(1,.5); c=Eigen::VectorXd::Zero(1);
    if (ipm_presolve::refine_primal(A,b,c,lo,hi,sense,x,1e-9) || x[0] != .5)
        std::exit(EXIT_FAILURE);
}

void checkComplementarityGap() {
    Eigen::VectorXd x(2), s(2), v(1), w(1);
    x << 2.,3.; s << 4.,5.; v << 7.; w << 11.;
    // 2*4+3*5+7*11=100; tau=2, homogeneous dual objective=-3.
    if (ipm::relative_complementarity_gap(x,s,v,w,2.,-3.) != 10.)
        std::exit(EXIT_FAILURE);
    if (std::numeric_limits< long double >::max_exponent >
        std::numeric_limits< double >::max_exponent) {
        for (double scale : {0x1p-900, 0x1p900})
            if (ipm::relative_complementarity_gap(x*scale,s*scale,v*scale,w*scale,
                                                 2.*scale,-3.*scale) != 10.)
                std::exit(EXIT_FAILURE);
    }
    Eigen::VectorXd empty;
    if (ipm::relative_complementarity_gap(x,s,empty,empty,2.,0.) != 5.75)
        std::exit(EXIT_FAILURE);
}

void checkCombinedCertificates() {
    Eigen::SparseMatrix< double > A(2, 1);
    A.insert(0, 0) = 1.;
    A.insert(1, 0) = 1.;
    Eigen::VectorXd b(2), sense = Eigen::VectorXd::Ones(2), y(2), lo(1), hi(1);
    b << 1., 2.;
    y << -1., 1.;
    lo << -10.;
    hi << 10.;
    if (!ipm_presolve::verify_box_certificate(A, b, lo, hi, sense, y))
        std::exit(EXIT_FAILURE);
    b << 1., 1.;
    if (ipm_presolve::verify_box_certificate(A, b, lo, hi, sense, y))
        std::exit(EXIT_FAILURE);
    b << 1., 2.;
    sense << -1., 0.;
    if (ipm_presolve::verify_box_certificate(A, b, lo, hi, sense, y))
        std::exit(EXIT_FAILURE);
    sense.setOnes();
    lo[0] = -std::numeric_limits< double >::infinity();
    hi[0] = std::numeric_limits< double >::infinity();
    // Exact cancellation is provable even with free variables.
    if (!ipm_presolve::verify_box_certificate(A, b, lo, hi, sense, y))
        std::exit(EXIT_FAILURE);
    y[1] = std::nextafter(1., 2.);
    if (ipm_presolve::verify_box_certificate(A, b, lo, hi, sense, y))
        std::exit(EXIT_FAILURE);
}

void checkExactProducts() {
    using ipm_presolve::detail::ExactProductSum;
    ExactProductSum sum;
    sum.add_product(1., 1.);
    sum.add_product(2., 1.);
    sum.add_product(-3., 1.);
    if (!sum.is_zero() || sum.sign() != 0)
        std::exit(EXIT_FAILURE);
    sum.add_product(1e308, 1e308);
    sum.add_product(-1e308, 1e308);
    if (!sum.is_zero() || sum.sign() != 0)
        std::exit(EXIT_FAILURE);
    const double tiny = std::numeric_limits< double >::denorm_min();
    sum.add_product(tiny, tiny);
    if (sum.is_zero() || sum.sign() != 1)
        std::exit(EXIT_FAILURE);
    sum.add_product(-tiny, tiny);
    if (!sum.is_zero() || sum.sign() != 0)
        std::exit(EXIT_FAILURE);
    sum.add_product(1., std::nextafter(1., 2.));
    sum.add_product(-1., 1.);
    if (sum.is_zero() || sum.sign() != 1)
        std::exit(EXIT_FAILURE);
    // Distributivity exercises carries with unlike product decompositions.
    std::mt19937_64 random(42);
    for (int trial = 0; trial < 4000; ++trial) {
        const double a =
            std::ldexp(1. + (random() >> 11) * 0x1p-53, static_cast< int >(random() % 1801) - 900);
        const int exponent = static_cast< int >(random() % 1801) - 900;
        const double b = std::ldexp(static_cast< double >(random() % (1u << 25)), exponent);
        const double c = std::ldexp(static_cast< double >(random() % (1u << 25)), exponent);
        ExactProductSum identity;
        identity.add_product(a, b);
        identity.add_product(a, c);
        identity.add_product(-a, b + c);
        if (!identity.is_zero())
            std::exit(EXIT_FAILURE);
        identity.add_product(tiny, tiny);
        if (identity.is_zero() || identity.sign() != 1)
            std::exit(EXIT_FAILURE);
    }
    ExactProductSum pairs;
    for (int e = -1074; e <= 1023; ++e) {
        const double a = std::ldexp(1., e);
        const double b = std::ldexp(1.5, -e / 2);
        pairs.add_product(a, b);
        pairs.add_product(-b, a);
    }
    if (!pairs.is_zero())
        std::exit(EXIT_FAILURE);
    pairs.add_product(std::numeric_limits< double >::infinity(), 0.);
    if (pairs.is_zero() || pairs.sign().has_value())
        std::exit(EXIT_FAILURE);
    ExactProductSum negative;
    negative.add_product(-tiny, tiny);
    if (negative.sign() != -1)
        std::exit(EXIT_FAILURE);
    negative.add_product(tiny, tiny);
    if (negative.sign() != 0)
        std::exit(EXIT_FAILURE);
}

void checkRoundedProducts() {
    using ipm_presolve::detail::ExactProductSum;
    ExactProductSum cancellation;
    cancellation.add_product(1e308, 1e308);
    cancellation.add_product(1e-300, 1.);
    cancellation.add_product(-1e308, 1e308);
    if (cancellation.rounded() != 1e-300)
        std::exit(EXIT_FAILURE);
    ExactProductSum tie;
    tie.add_product(1., 1.);
    tie.add_product(0x1p-53, 1.);
    if (tie.rounded() != 1.)
        std::exit(EXIT_FAILURE);
    tie.add_product(0x1p-52, 1.);
    if (tie.rounded() != 1. + 0x1p-51)
        std::exit(EXIT_FAILURE);
    const double tiny = std::numeric_limits< double >::denorm_min();
    ExactProductSum underflow;
    underflow.add_product(-tiny, .5);
    if (underflow.rounded() != 0. || !std::signbit(underflow.rounded()))
        std::exit(EXIT_FAILURE);
    ExactProductSum subnormal;
    subnormal.add_product(tiny, 1.5);
    if (subnormal.rounded() != 2. * tiny)
        std::exit(EXIT_FAILURE);
    ExactProductSum overflow;
    overflow.add_product(std::numeric_limits< double >::max(), 2.);
    if (overflow.rounded() != std::numeric_limits< double >::infinity())
        std::exit(EXIT_FAILURE);
    overflow.add_product(std::numeric_limits< double >::quiet_NaN(), 1.);
    if (!std::isnan(overflow.rounded()))
        std::exit(EXIT_FAILURE);
}

void checkRecessionCertificates() {
    Eigen::SparseMatrix< double, Eigen::RowMajor > A(1, 2);
    A.insert(0, 0) = 3.;
    A.insert(0, 1) = -1.;
    Eigen::VectorXd c = Eigen::VectorXd::Constant(2, -1.);
    Eigen::VectorXd lo = Eigen::VectorXd::Zero(2);
    Eigen::VectorXd hi = Eigen::VectorXd::Constant(2, std::numeric_limits< double >::infinity());
    Eigen::VectorXd sense = Eigen::VectorXd::Ones(1), d(2);
    d << 1., 3.;
    auto verify = [&]() {
        return ipm_presolve::verify_recession_certificate(A, c, lo, hi, sense, d);
    };
    if (!verify())
        std::exit(EXIT_FAILURE);
    d[1] = std::nextafter(3., 4.);
    if (verify())
        std::exit(EXIT_FAILURE); // A tiny equality residual is not zero.
    sense[0] = -1.;
    if (verify())
        std::exit(EXIT_FAILURE); // Nor is a negative >= direction admissible.
    sense[0] = 0.;
    if (!verify())
        std::exit(EXIT_FAILURE);
    sense[0] = 1.;
    d[1] = 3.;
    hi.setOnes();
    if (verify())
        std::exit(EXIT_FAILURE); // Finite upper bounds block positive recession.
    hi.setConstant(std::numeric_limits< double >::infinity());
    c.setZero();
    if (verify())
        std::exit(EXIT_FAILURE); // Strict descent is necessary.
    c.setOnes();
    if (verify())
        std::exit(EXIT_FAILURE);
    lo.setConstant(-std::numeric_limits< double >::infinity());
    hi.setZero();
    d << -1., -3.;
    if (!verify())
        std::exit(EXIT_FAILURE);
    hi.setConstant(std::numeric_limits< double >::infinity());
    A.coeffRef(0, 0) = 1e308;
    A.coeffRef(0, 1) = -1e308;
    d.setConstant(-2.);
    if (!verify())
        std::exit(EXIT_FAILURE); // Overflowing products cancel exactly.
    d[0] = std::numeric_limits< double >::quiet_NaN();
    if (verify())
        std::exit(EXIT_FAILURE);
    A.coeffRef(0, 0) = 3. * 1e100;
    A.coeffRef(0, 1) = -1e100;
    c.setConstant(-1.);
    lo.setZero();
    d << 1., 3.;
    const Eigen::SparseMatrix< double > columns = A;
    const auto recovered =
        ipm_presolve::recover_recession_certificate(columns, c, lo, hi, sense, d);
    if (recovered.size() != 2 ||
        !ipm_presolve::verify_recession_certificate(A, c, lo, hi, sense, recovered))
        std::exit(EXIT_FAILURE);
}

void checkExactRowScaling() {
    const double tiny = std::numeric_limits< double >::denorm_min();
    Eigen::SparseMatrix< double > A(3, 2);
    A.insert(0, 0) = 16.;
    A.insert(0, 1) = 17. * tiny;
    A.insert(1, 0) = 16.;
    A.insert(1, 1) = 16. * tiny;
    A.insert(2, 0) = 16.;
    Eigen::VectorXd b(3);
    b << 1., 1., 17. * tiny;
    const auto divisor = ipm_presolve::exact_row_divisors(A, b);
    if (divisor[0] != 1. || divisor[1] != 16. || divisor[2] != 1.)
        std::exit(EXIT_FAILURE);
    std::mt19937_64 random(912);
    auto value = [&]() {
        const uint64_t bits = (random() & ((uint64_t(1) << 52) - 1)) | ((random() % 2047) << 52) |
                              ((random() % 2) << 63);
        return std::bit_cast< double >(bits);
    };
    for (int trial = 0; trial < 2000; ++trial) {
        for (int row = 0; row < 3; ++row) {
            b[row] = value();
            for (int col = 0; col < 2; ++col)
                A.coeffRef(row, col) = value();
        }
        const auto scales = ipm_presolve::exact_row_divisors(A, b);
        for (int row = 0; row < 3; ++row) {
            if (!std::isfinite(scales[row]) || scales[row] <= 0.)
                std::exit(EXIT_FAILURE);
            for (double original : {b[row], A.coeff(row, 0), A.coeff(row, 1)}) {
                ipm_presolve::detail::ExactProductSum residual;
                residual.add_product(original / scales[row], scales[row]);
                residual.add_product(-original, 1.);
                if (!residual.is_zero())
                    std::exit(EXIT_FAILURE);
            }
        }
    }
}

void checkExactBoxActivity() {
    Eigen::SparseMatrix< double > A(1, 3);
    A.insert(0, 0) = 1e308;
    A.insert(0, 1) = 1.;
    A.insert(0, 2) = -1e308;
    Eigen::VectorXd lo(3), hi(3), b(1), sense(1);
    lo << 0., 1., 1.;
    hi << 1., 3., 2.;
    b[0] = std::nextafter(3., 4.);
    sense[0] = -1.;
    auto proof = [&]() { return ipm_presolve::row_bound_contradiction(A, b, lo, hi, sense); };
    if (proof().multiplier != 1.)
        std::exit(EXIT_FAILURE);
    b[0] = 3.;
    if (proof().row >= 0)
        std::exit(EXIT_FAILURE);
    lo << 1., 1., 0.;
    hi << 2., 3., 1.;
    b[0] = std::nextafter(1., 0.);
    sense[0] = 0.;
    if (proof().multiplier != -1.)
        std::exit(EXIT_FAILURE);
    b[0] = 1.;
    if (proof().row >= 0)
        std::exit(EXIT_FAILURE);
    // An infinite selected endpoint cannot supply a finite bound proof.
    lo[0] = -std::numeric_limits< double >::infinity();
    b[0] = 0.;
    if (proof().row >= 0)
        std::exit(EXIT_FAILURE);
}

void checkStandardFormElimination() {
    Eigen::SparseMatrix< double > A(2, 5);
    const double values[2][5] = {{3., 1., -2., 4., -1.}, {-1., 2., 1., -3., 2.}};
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 5; ++j)
            A.insert(i, j) = values[i][j];
    const double inf = std::numeric_limits< double >::infinity();
    Eigen::VectorXd b(2), c(5), lo(5), hi(5), sense(2);
    b << -5., 5.;
    c << 1e200, -1., 2., 3., -4.;
    lo << 2., -inf, -inf, -1., 3.;
    hi << 2., inf, 5., 4., inf;
    sense << -1., 0.;
    const auto form = ipm_presolve::make_standard_form(A, b, c, lo, hi, sense);
    Eigen::VectorXi pos(5), neg(5);
    pos << -1, 0, 1, 2, 3;
    neg << -1, 4, -1, -1, -1;
    if (form.A.rows() != 2 || form.A.cols() != 7 || form.positive != pos || form.negative != neg ||
        form.upper_indices.size() != 1 || form.upper_indices[0] != 2 ||
        form.upper_values[0] != 1.25)
        std::exit(EXIT_FAILURE);
    if (form.row_divisor[0] != 16. || form.row_divisor[1] != 8. || form.b[0] != .375 ||
        form.b[1] != -.875 || form.c.lpNorm< Eigen::Infinity >() != 12.)
        std::exit(EXIT_FAILURE);
    Eigen::VectorXd z(7);
    z << 0., 1., 2., 2., 2., 0., 0.;
    z.array() /= form.column_scale.array();
    if ((form.A * z - form.b).lpNorm< Eigen::Infinity >() != 0. || form.A.coeff(0, 5) != -1. ||
        form.A.coeff(1, 6) != 1.)
        std::exit(EXIT_FAILURE);
    // Scale an exact shifted RHS before converting to double, avoiding overflow.
    Eigen::SparseMatrix< double > large(1, 2);
    const double huge = 0x1p600;
    large.insert(0, 0) = huge;
    large.insert(0, 1) = -huge;
    Eigen::VectorXd bb(1), cc(2), ll(2), hh(2), ss(1);
    bb << 0.;
    cc << 0., 1.;
    ll << huge, 0.;
    hh << huge, inf;
    ss << 1.;
    const auto scaled = ipm_presolve::make_standard_form(large, bb, cc, ll, hh, ss);
    if (scaled.b[0] != -huge || scaled.A.coeff(0, 0) != -huge || scaled.column_scale[0] != huge)
        std::exit(EXIT_FAILURE);
}

void checkRedundantEqualities() {
    const double tiny = std::numeric_limits< double >::denorm_min();
    Eigen::SparseMatrix< double > A(8, 2);
    const double values[8][2] = {{1., 2.}, {2., 4.}, {-3., -6.}, {tiny, 2.*tiny},
                                 {1., 2.}, {1., 2.}, {1e-300, 1e300},
                                 {2e-300, std::nextafter(2e300, 3e300)}};
    for (int i = 0; i < 8; ++i)
        for (int j = 0; j < 2; ++j) A.insert(i,j) = values[i][j];
    Eigen::VectorXd b(8), sense = Eigen::VectorXd::Ones(8);
    b << 3., 6., -9., 3.*tiny, std::nextafter(3., 4.), 3., 0., 0.;
    sense[5] = 0.;
    const auto representatives = ipm_presolve::equality_representatives(A,b,sense);
    Eigen::VectorXi expected(8); expected << 0,0,0,0,4,5,6,7;
    if (representatives != expected) std::exit(EXIT_FAILURE);
    Eigen::VectorXd lo = Eigen::VectorXd::Zero(2), hi = Eigen::VectorXd::Ones(2);
    const auto form = ipm_presolve::make_standard_form(A,b,lo,lo,hi,sense);
    Eigen::VectorXi retained(5); retained << 0,4,5,6,7;
    if (form.original_rows != retained || form.A.rows() != 5 || form.b.size() != 5 ||
        form.row_divisor.size() != 5)
        std::exit(EXIT_FAILURE);
    // Both products exceed double's range; exact cancellation still proves it.
    Eigen::SparseMatrix< double > large(2,2);
    large.insert(0,0)=1e300; large.insert(0,1)=1e300;
    large.insert(1,0)=5e299; large.insert(1,1)=5e299;
    Eigen::VectorXd bb(2); bb << 1e300,5e299;
    if (ipm_presolve::equality_representatives(large,bb,Eigen::VectorXd::Ones(2))[1] != 0)
        std::exit(EXIT_FAILURE);
    large.coeffRef(0,0)=tiny; large.coeffRef(0,1)=2.*tiny;
    large.coeffRef(1,0)=2.*tiny; large.coeffRef(1,1)=4.*tiny;
    bb << 3.*tiny,6.*tiny;
    if (ipm_presolve::equality_representatives(large,bb,Eigen::VectorXd::Ones(2))[1] != 0)
        std::exit(EXIT_FAILURE);
    // Ordinary double multiplication would see only zeros in this comparison.
    large.coeffRef(1,1)=5.*tiny;
    if (ipm_presolve::equality_representatives(large,bb,Eigen::VectorXd::Ones(2))[1] != 1)
        std::exit(EXIT_FAILURE);
}

void checkCenteredStandardForm() {
    Eigen::SparseMatrix< double > A(2, 2);
    A.insert(0, 0) = 1.; A.insert(0, 1) = 2.;
    A.insert(1, 0) = 2.; A.insert(1, 1) = -1.;
    Eigen::VectorXd x(2), c(2), sense = Eigen::VectorXd::Ones(2);
    x << 1., -2.; c << 1., -2.;
    const Eigen::VectorXd b = A * x;
    for (double width : {4., 0x1p600, 0x1p1000}) {
        const Eigen::VectorXd lo = Eigen::VectorXd::Constant(2, -width), hi = -lo;
        const auto form = ipm_presolve::make_standard_form(A, b, c, lo, hi, sense);
        if (form.A.rows() != 6 || form.A.cols() != 8 || form.core_columns != 4 ||
            form.upper_indices.size() != 0 || !form.anchor.isZero())
            std::exit(EXIT_FAILURE);
        Eigen::VectorXd z = Eigen::VectorXd::Zero(form.A.cols());
        for (int j = 0; j < 2; ++j) {
            z[form.positive[j]] = std::max(x[j], 0.) / form.column_scale[form.positive[j]];
            z[form.negative[j]] = std::max(-x[j], 0.) / form.column_scale[form.negative[j]];
        }
        const Eigen::VectorXd lhs = form.A * z;
        for (int j = form.core_columns; j < form.A.cols(); ++j) {
            Eigen::SparseMatrix< double >::InnerIterator it(form.A, j);
            z[j] = (form.b[it.row()] - lhs[it.row()]) / it.value();
            if (z[j] < 0.) std::exit(EXIT_FAILURE);
        }
        if ((form.A * z - form.b).lpNorm< Eigen::Infinity >() > 1e-15 ||
            form.c.dot(z) != c.dot(x))
            std::exit(EXIT_FAILURE);
        const auto legacy = ipm_presolve::make_standard_form(A, b, c, lo, hi, sense, false);
        if (legacy.A.rows() != 2 || legacy.upper_indices.size() != 2)
            std::exit(EXIT_FAILURE);
    }
    // Rank-deficient equalities and inequalities cannot justify centering.
    Eigen::VectorXd lo = Eigen::VectorXd::Constant(2, -1e200), hi = -lo;
    A.coeffRef(1, 0) = 1.; A.coeffRef(1, 1) = 2.;
    if (ipm_presolve::equality_determined(A, lo, hi, sense)) std::exit(EXIT_FAILURE);
    A.coeffRef(1, 0) = 2.; A.coeffRef(1, 1) = -1.;
    sense[1] = 0.;
    if (ipm_presolve::equality_determined(A, lo, hi, sense)) std::exit(EXIT_FAILURE);
    // A huge bound row must retain tiny, exactly representable coefficients.
    A.setIdentity(); sense.setOnes();
    const auto tiny = ipm_presolve::make_standard_form(
        A, Eigen::VectorXd::Constant(2, 0x1p-1000), c, lo, hi, sense);
    if (tiny.row_divisor[2] != 1. || tiny.A.coeff(2, tiny.positive[0]) != 0x1p-1000 ||
        tiny.A.coeff(2, tiny.negative[0]) != -0x1p-1000)
        std::exit(EXIT_FAILURE);
}

void checkRandomStandardForms() {
    std::mt19937_64 random(43);
    const double inf = std::numeric_limits< double >::infinity();
    for (int trial = 0; trial < 1000; ++trial) {
        Eigen::SparseMatrix< double > A(4, 12);
        Eigen::VectorXd x(12), c(12), lo(12), hi(12), offset(12), sense(4);
        for (int j = 0; j < 12; ++j) {
            const double anchor = static_cast< int >(random() % 9) - 4;
            c[j] = static_cast< int >(random() % 9) - 4;
            switch ((j + trial) % 5) {
            case 0:
                lo[j] = hi[j] = x[j] = anchor;
                break;
            case 1:
                lo[j] = -inf;
                hi[j] = inf;
                x[j] = anchor;
                break;
            case 2:
                lo[j] = -inf;
                hi[j] = anchor;
                x[j] = anchor - 2.;
                break;
            case 3:
                lo[j] = anchor;
                hi[j] = inf;
                x[j] = anchor + 2.;
                break;
            default:
                lo[j] = anchor;
                hi[j] = anchor + 4.;
                x[j] = anchor + 2.;
                break;
            }
            offset[j] = std::isfinite(lo[j]) ? lo[j] : std::isfinite(hi[j]) ? hi[j] : 0.;
            for (int i = 0; i < 4; ++i)
                A.insert(i, j) = static_cast< int >(random() % 17) - 8;
        }
        sense << -1., 0., 1., 1.;
        const Eigen::VectorXd b = A * x;
        const auto form = ipm_presolve::make_standard_form(A, b, c, lo, hi, sense);
        Eigen::VectorXd z = Eigen::VectorXd::Zero(form.c.size());
        for (int j = 0; j < 12; ++j) {
            if (form.positive[j] < 0) {
                if (form.negative[j] != -1)
                    std::exit(EXIT_FAILURE);
                if (lo[j] != hi[j]) {
                    for (Eigen::SparseMatrix< double >::InnerIterator it(A, j); it; ++it)
                        if (it.value() != 0.)
                            std::exit(EXIT_FAILURE);
                }
                x[j] = offset[j] = form.anchor[j];
            } else if (form.negative[j] >= 0) {
                z[form.positive[j]] = std::max(x[j], 0.);
                z[form.negative[j]] = std::max(-x[j], 0.);
            } else
                z[form.positive[j]] = std::isfinite(lo[j]) ? x[j] - lo[j] : hi[j] - x[j];
        }
        z.array() /= form.column_scale.array();
        if ((form.A * z - form.b).lpNorm< Eigen::Infinity >() != 0. ||
            form.c.dot(z) != c.dot(x) - c.dot(offset))
            std::exit(EXIT_FAILURE);
    }
    Eigen::SparseMatrix< double > A(2, 1);
    A.insert(0, 0) = 1e200;
    A.insert(1, 0) = 1e200;
    Eigen::VectorXd b(2), lo(1), hi(1), sense(2), y(2);
    b << 1., 2.;
    lo << 1.;
    hi << 1.;
    sense.setOnes();
    y << -1., 1.;
    if (!ipm_presolve::verify_box_certificate(A, b, lo, hi, sense, y))
        std::exit(EXIT_FAILURE);
}

void checkScaledRounding() {
    std::mt19937_64 random(845);
    for (int trial = 0; trial < 10000; ++trial) {
        const uint64_t bits = (random() & ((uint64_t(1) << 52) - 1)) | ((random() % 2047) << 52) |
                              ((random() % 2) << 63);
        const double original = std::bit_cast< double >(bits);
        const int adjustment = static_cast< int >(random() % 2099) - 1024;
        ipm_presolve::detail::ExactProductSum exact;
        exact.add_product(original, 1.);
        if (std::bit_cast< uint64_t >(exact.rounded(adjustment)) !=
            std::bit_cast< uint64_t >(std::scalbn(original, adjustment)))
            std::exit(EXIT_FAILURE);
    }
    ipm_presolve::detail::ExactProductSum exact;
    const double tiny = std::numeric_limits< double >::denorm_min();
    exact.add_product(tiny, tiny);
    if (exact.rounded(1074) != tiny)
        std::exit(EXIT_FAILURE);
    exact.add_product(0x1p600, 0x1p600);
    if (exact.rounded(-600) != 0x1p600)
        std::exit(EXIT_FAILURE);
}

void checkOriginalRowUnits() {
    const double inf = std::numeric_limits< double >::infinity();
    Eigen::SparseMatrix< double, Eigen::RowMajor > A(1,1);
    A.insert(0,0)=0x1p40;
    Eigen::VectorXd b=Eigen::VectorXd::Zero(1), lo=Eigen::VectorXd::Constant(1,-inf),
                    hi=-lo, sense=Eigen::VectorXd::Ones(1), x(1);
    x << 0x1p-50;
    for (double kind : {1.,0.}) {
        sense[0]=kind;
        if (ipm_presolve::original_primal_feasible(A,b,lo,hi,sense,x,1e-9))
            std::exit(EXIT_FAILURE);
    }
    sense[0]=-1.;
    if (!ipm_presolve::original_primal_feasible(A,b,lo,hi,sense,x,1e-9))
        std::exit(EXIT_FAILURE);
    b[0]=0x1p40; x[0]=1.+0x1p-40; sense[0]=1.;
    if (!ipm_presolve::original_primal_feasible(A,b,lo,hi,sense,x,1e-9))
        std::exit(EXIT_FAILURE);
    // Scaling by the row coefficient underflows this nonzero residual to zero.
    A.resize(1,2); A.insert(0,0)=0x1p1000;
    A.insert(0,1)=std::nextafter(0x1p1000,inf);
    b[0]=0.; lo=Eigen::VectorXd::Constant(2,-inf); hi=-lo; x.resize(2);
    x << std::numeric_limits< double >::denorm_min(),-std::numeric_limits< double >::denorm_min();
    if (ipm_presolve::original_primal_feasible(A,b,lo,hi,sense,x,0x1p-200))
        std::exit(EXIT_FAILURE);
    // A huge fixed shift must not enlarge the caller's original zero-RHS gate.
    A.coeffRef(0,1)=-0x1p1000;
    lo[0]=hi[0]=x[0]=0x1p1000;
    x[1]=0x1p1000;
    if (!ipm_presolve::original_primal_feasible(A,b,lo,hi,sense,x,1e-9))
        std::exit(EXIT_FAILURE);
    x[1]=0x1p1000*(1.+0x1p-40);
    if (ipm_presolve::original_primal_feasible(A,b,lo,hi,sense,x,1e-9))
        std::exit(EXIT_FAILURE);
    // The same fixed-offset rule applies when movable coefficients have unit size.
    A.coeffRef(0,0)=0x1p600; A.coeffRef(0,1)=1.;
    lo[0]=hi[0]=x[0]=1.; x[1]=-std::nextafter(0x1p600,inf);
    if (ipm_presolve::original_primal_feasible(A,b,lo,hi,sense,x,1e-9))
        std::exit(EXIT_FAILURE);
    x[1]=-0x1p600;
    if (!ipm_presolve::original_primal_feasible(A,b,lo,hi,sense,x,1e-9))
        std::exit(EXIT_FAILURE);
}

void checkOriginalPrimalValidation() {
    Eigen::SparseMatrix< double, Eigen::RowMajor > A(1, 3);
    A.insert(0, 0) = 1e200;
    A.insert(0, 1) = 1.;
    A.insert(0, 2) = -1e200;
    Eigen::VectorXd b(1), lo(3), hi(3), sense(1), x(3);
    b << 2.;
    lo << 1., 1., 1.;
    hi << 1., 3., 1.;
    sense << 1.;
    x << 1., 1., 1.;
    if (ipm_presolve::original_primal_feasible(A, b, lo, hi, sense, x, 1e-9))
        std::exit(EXIT_FAILURE);
    x[1] = 2.;
    if (!ipm_presolve::original_primal_feasible(A, b, lo, hi, sense, x, 1e-9))
        std::exit(EXIT_FAILURE);
    x[1] = 3.;
    sense[0] = -1.;
    if (!ipm_presolve::original_primal_feasible(A, b, lo, hi, sense, x, 1e-9))
        std::exit(EXIT_FAILURE);
    sense[0] = 0.;
    if (ipm_presolve::original_primal_feasible(A, b, lo, hi, sense, x, 1e-9))
        std::exit(EXIT_FAILURE);
    x[1] = 4.;
    sense[0] = -1.;
    if (ipm_presolve::original_primal_feasible(A, b, lo, hi, sense, x, 1e-9))
        std::exit(EXIT_FAILURE);
    Eigen::SparseMatrix< double, Eigen::RowMajor > scalar(1, 1);
    scalar.insert(0, 0) = 1.;
    Eigen::VectorXd bb(1), ll(1), hh(1), ss(1), xx(1);
    bb << 1.;
    ll << -1e200;
    hh << 1e200;
    ss << 1.;
    xx << 1e190;
    if (ipm_presolve::original_primal_feasible(scalar, bb, ll, hh, ss, xx, 1e-9))
        std::exit(EXIT_FAILURE);
    xx << 1.;
    if (!ipm_presolve::original_primal_feasible(scalar, bb, ll, hh, ss, xx, 1e-9))
        std::exit(EXIT_FAILURE);
    Eigen::SparseMatrix< double > one(1, 1);
    one.insert(0, 0) = 1.;
    Eigen::VectorXd tiny_cost(1), zero(1), tiny_upper(1);
    tiny_cost << 1e-300;
    zero << 0.;
    tiny_upper << 1e-300;
    const auto declined =
        ipm_presolve::make_standard_form(one, zero, tiny_cost, zero, tiny_upper, ss);
    if (declined.column_scale[0] != 1. || declined.c[0] != 1e-300)
        std::exit(EXIT_FAILURE);
}

void checkSeparableColumns() {
    const double inf = std::numeric_limits< double >::infinity();
    const double tiny = std::numeric_limits< double >::denorm_min();
    if (ipm_presolve::separable_column(tiny, -inf, 3.).recession != -1. ||
        ipm_presolve::separable_column(-tiny, -2., inf).recession != 1. ||
        ipm_presolve::separable_column(tiny, -3., 7.).value != -3. ||
        ipm_presolve::separable_column(-tiny, -3., 7.).value != 7. ||
        ipm_presolve::separable_column(0., 2., inf).value != 2. ||
        ipm_presolve::separable_column(-0., -inf, -2.).value != -2.)
        std::exit(EXIT_FAILURE);
    Eigen::SparseMatrix< double > A(1, 4);
    A.insert(0, 0) = 1.;
    A.insert(0, 1) = 0.;
    A.insert(0, 3) = -0.;
    Eigen::VectorXd b(1), c(4), lo(4), hi(4), sense(1);
    b << 1.;
    c << 1., -tiny, -tiny, 0.;
    lo << 0., -2., -inf, -inf;
    hi << inf, 7., 3., inf;
    sense << 1.;
    const auto form = ipm_presolve::make_standard_form(A, b, c, lo, hi, sense);
    if (form.A.cols() != 1 || form.positive[0] != 0 || form.upper_indices.size() != 0 ||
        form.anchor[1] != 7. || form.anchor[2] != 3. || form.anchor[3] != 0. ||
        form.positive[1] != -1 || form.positive[2] != -1 || form.positive[3] != -1)
        std::exit(EXIT_FAILURE);
    lo[0] = hi[0] = 1.;
    const auto determined = ipm_presolve::make_standard_form(A, b, c, lo, hi, sense);
    if (determined.A.cols() != 0 || !(determined.positive.array() < 0).all())
        std::exit(EXIT_FAILURE);
    Eigen::SparseMatrix< double > nonzero(1, 2);
    nonzero.insert(0, 0) = 1.;
    nonzero.insert(0, 1) = tiny;
    Eigen::VectorXd cc(2), ll(2), hh(2);
    cc << 0., -tiny;
    ll.setZero();
    hh.setConstant(inf);
    const auto retained = ipm_presolve::make_standard_form(nonzero, b, cc, ll, hh, sense);
    if (retained.positive[1] < 0)
        std::exit(EXIT_FAILURE);
}

void checkSingletonSolutions() {
    const double inf = std::numeric_limits< double >::infinity();
    const double tiny = std::numeric_limits< double >::denorm_min();
    ipm_presolve::detail::ExactProductSum rhs;
    rhs.add_product(0x1p-1022, tiny);
    if (ipm_presolve::exact_quotient(rhs, 0x1p-1022) != tiny ||
        ipm_presolve::exact_quotient(rhs, 0.))
        std::exit(EXIT_FAILURE);
    std::mt19937_64 random(882);
    auto finite_value = [&]() {
        const uint64_t bits = (random() & ((uint64_t(1) << 52) - 1)) | ((random() % 2047) << 52) |
                              ((random() % 2) << 63);
        return std::bit_cast< double >(bits);
    };
    for (int trial = 0; trial < 2000; ++trial) {
        const double a = finite_value(), quotient = finite_value();
        if (a == 0.)
            continue;
        ipm_presolve::detail::ExactProductSum product;
        product.add_product(a, quotient);
        const auto recovered = ipm_presolve::exact_quotient(product, a);
        if (!recovered || *recovered != quotient)
            std::exit(EXIT_FAILURE);
    }
    ipm_presolve::detail::ExactProductSum irrational;
    irrational.add_product(1., 1.);
    if (ipm_presolve::exact_quotient(irrational, 3.))
        std::exit(EXIT_FAILURE);
    ipm_presolve::detail::ExactProductSum large;
    large.add_product(std::numeric_limits< double >::max(), std::numeric_limits< double >::max());
    if (large.rounded(-1024) != std::nextafter(std::numeric_limits< double >::max(), 0.))
        std::exit(EXIT_FAILURE);
    Eigen::SparseMatrix< double > A(3, 3);
    A.insert(0, 0) = 1e200;
    A.insert(0, 1) = 1.;
    A.insert(1, 2) = -2.;
    A.insert(2, 1) = 1.;
    A.insert(2, 2) = 1.;
    Eigen::VectorXd b(3), c(3), lo(3), hi(3), sense(3);
    b << 1e200, 6., -3.;
    c << 0., 3., -4.;
    lo << 1., -inf, -inf;
    hi << 1., inf, inf;
    sense << 1., 1., 0.;
    const std::vector< unsigned char > used = {1, 1, 1};
    const auto solved = ipm_presolve::exact_singleton_solution(A, b, c, lo, hi, sense, used, 1e-9);
    if (!solved || solved->point[0] != 1. || solved->point[1] != 0. || solved->point[2] != -3. ||
        solved->dual[0] != 3. || solved->dual[1] != 2. || solved->dual[2] != 0.)
        std::exit(EXIT_FAILURE);
    b[2] = -4.;
    if (ipm_presolve::exact_singleton_solution(A, b, c, lo, hi, sense, used, 1e-9))
        std::exit(EXIT_FAILURE);
    Eigen::SparseMatrix< double > scalar(1, 1);
    scalar.insert(0, 0) = 3.;
    Eigen::VectorXd bb(1), cc(1), ll(1), hh(1), ss(1);
    bb << 3.;
    cc << 1.;
    ll << -inf;
    hh << inf;
    ss << 1.;
    if (ipm_presolve::exact_singleton_solution(scalar, bb, cc, ll, hh, ss, {1}, 1e-30) ||
        !ipm_presolve::exact_singleton_solution(scalar, bb, cc, ll, hh, ss, {1}, 1e-9))
        std::exit(EXIT_FAILURE);
}

int main() {
    checkParallelRows();
    checkRegularizationSchedule();
    checkPrimalRefinement();
    checkOriginalRowUnits();
    checkComplementarityGap();
    checkRedundantEqualities();
    checkCenteredStandardForm();
    checkSingletonSolutions();
    checkSeparableColumns();
    checkOriginalPrimalValidation();
    checkRandomStandardForms();
    checkScaledRounding();
    checkStandardFormElimination();
    checkExactBoxActivity();
    checkExactRowScaling();
    checkRoundedProducts();
    checkRecessionCertificates();
    checkExactProducts();
    checkCombinedCertificates();
    Eigen::SparseMatrix< double > A(1, 2);
    A.insert(0, 0) = 1.;
    A.insert(0, 1) = 2.;
    Eigen::VectorXd lo = Eigen::VectorXd::Zero(2), hi = Eigen::VectorXd::Ones(2);
    Eigen::VectorXd b(1), sense(1);
    sense[0] = -1.;
    b[0] = 4.;
    auto c = ipm_presolve::row_bound_contradiction(A, b, lo, hi, sense);
    if (c.row != 0 || c.multiplier != 1.)
        return EXIT_FAILURE;
    b[0] = 3.;
    if (ipm_presolve::row_bound_contradiction(A, b, lo, hi, sense).row >= 0)
        return EXIT_FAILURE;
    b[0] = std::nextafter(3., 4.);
    // A double-ULP gap is certifiable when long double has wider precision.
    if (std::numeric_limits< long double >::digits > std::numeric_limits< double >::digits &&
        ipm_presolve::row_bound_contradiction(A, b, lo, hi, sense).row < 0)
        return EXIT_FAILURE;
    // Severe cancellation: each product and each sum needs outward rounding.
    A.coeffRef(0, 0) = 1e200;
    A.coeffRef(0, 1) = -1e200;
    lo.setOnes();
    hi.setOnes();
    b[0] = 0.;
    sense[0] = 1.;
    if (ipm_presolve::row_bound_contradiction(A, b, lo, hi, sense).row >= 0)
        return EXIT_FAILURE;
    lo.setConstant(-std::numeric_limits< double >::infinity());
    hi.setConstant(std::numeric_limits< double >::infinity());
    if (ipm_presolve::row_bound_contradiction(A, b, lo, hi, sense).row >= 0)
        return EXIT_FAILURE;
}
