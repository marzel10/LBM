% SYMBOLIC CALCULATION MODULE FOR KBC
clear;clc;
% THIS FILE GIVES YOU EXPRESSION FOR THE KBC
% Lattice is D2Q9
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% 7  3  6
%  \ | /
%   \|/
% 4--1--2
%   /|\
%  / | \
% 8  5  9
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
NL = 9;
cxs = [0 0 1 1 1 0 -1 -1 -1];
cys = [0 1 1 0 -1 -1 -1 0 1];
weights = [4/9 1/9 1/36 1/9 1/36 1/9 1/36 1/9 1/36];
syms rho ux uy real;
% DEFINE EQUILIBRIUM DISTRIBUTION FUNCTION (HERE SECOND-ORDER POLYNOMIAL IS
% ASSUMED)
feq = rho * weights .* ( 1 + 3*(cxs*ux+cys*uy) + 9*(cxs*ux+cys*uy).^2/2 - 3*(ux.^2+uy.^2)/2 );
% GET MOMENTS TRANSFORM MATRIX (has shape NLxNL meaning for every of NL moments we have NL populations)
M(1,:) = 1 + 0*cxs; % coeficient for the 1st moment for every population
M(2,:) = cxs; % second moment
M(3,:) = cys;
M(4,:) = cxs.*cys;
M(5,:) = cxs.^2;
M(6,:) = cys.^2;
M(7,:) = cys.*cxs.^2;
M(8,:) = cxs.*cys.^2;
M(9,:) = cxs.^2.*cys.^2;
% GET INVERSE OF MOMENTS TRANSFORM MATRIX
Minv = inv(M);
% GET EQUILIBRIUM MOMENTS
for i=1:NL % for every moment
    Meq(i) = simplify(sum( M(i,:).*feq)); % pointwise multiply by their corresponding coefficients and sum over all populations
end
Meq
% SET K- S- AND H- EQUILIBRIUM MOMENTS 
Keq = Meq;
Keq(4) = 0;Keq(5) = 0;Keq(6) = 0;Keq(7) = 0; Keq(8) = 0;Keq(9) = 0; % k equilibrium moments are only the first three moments (density and momentum)
Seq = Meq;
Seq(1) = 0;Seq(2) = 0;Seq(3) = 0;Seq(7) = 0; Seq(8) = 0;Seq(9) = 0; % s equilibrium moments are only the 4th, 5th and 6th moments (stress tensor)
Heq = Meq;
Heq(1) = 0;Heq(2) = 0;Heq(3) = 0;Heq(4) = 0; Heq(5) = 0;Heq(6) = 0; % h equilibrium moments are only the 7th, 8th and 9th moments (higher-order moments)
% SET K- S- AND H- MOMENTS 
syms M0 Mx My Mxy Mxx Myy Mxxy Mxyy Mxxyy real;
K = [M0 Mx My 0 0 0 0 0 0];
S = [0 0 0 Mxy Mxx Myy 0 0 0];
H = [0 0 0 0 0 0 Mxxy Mxyy Mxxyy];
% GET K_i, S_i, H_i, Keq_i, Seq_i, Heq_i
for i=1:NL
    feqK(i) = simplify(sum(Keq.*Minv(i,:)));
    feqS(i) = simplify(sum(Seq.*Minv(i,:)));
    feqH(i) = simplify(sum(Heq.*Minv(i,:)));
    %
    fK(i) = simplify(sum(K.*Minv(i,:)));
    fS(i) = simplify(sum(S.*Minv(i,:)));
    fH(i) = simplify(sum(H.*Minv(i,:)));
end

% GET K_i, S_i, H_i DIRECTLY AS FUNCTION OF f_i
syms f1 f2 f3 f4 f5 f6 f7 f8 f9 real;
f = [f1 f2 f3 f4 f5 f6 f7 f8 f9];
for i=1:NL
    fK(i) = simplify(subs( fK(i), {M0, Mx, My}, {simplify(sum( M(1,:).*f)), simplify(sum( M(2,:).*f)), simplify(sum( M(3,:).*f)) }));
    fS(i) = simplify(subs( fS(i), {Mxy, Mxx, Myy}, {simplify(sum( M(4,:).*f)), simplify(sum( M(5,:).*f)), simplify(sum( M(6,:).*f)) }));
    fH(i) = simplify(subs( fH(i), {Mxxy, Mxyy, Mxxyy}, {simplify(sum( M(7,:).*f)), simplify(sum( M(8,:).*f)), simplify(sum( M(9,:).*f)) }));
end

% GET deltaS AND deltaH
deltaS = simplify(fS - feqS);
deltaH = simplify(fH - feqH);
% GET ENTROPIC DOT PRODUCT OF deltaS and deltaH
deltaSdotdeltaH = simplify( sum( deltaS.*deltaH./feq));
% GET ENTROPIC DOT PRODUCT OF deltaS and deltaS
deltaSdotdeltaS = simplify( sum( deltaS.*deltaS./feq));
% GET ENTROPIC DOT PRODUCT OF deltaS and deltaS
deltaHdotdeltaH = simplify( sum( deltaH.*deltaH./feq));
syms beta real;
gamma = 1/beta - (2 - 1/beta)*simplify(deltaSdotdeltaH/deltaHdotdeltaH);