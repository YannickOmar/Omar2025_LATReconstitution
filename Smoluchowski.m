% Author: Yannick Omar
% Date: October 2025

clc; clear; close all; 
%% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%          inputs      %%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
Nmono = 2000;            % monomer concentration at time t = 0
Tsim = 3E2;             % simulation time 

% material parameters
mat.P = 1E-4;           % sticking probabiltity
mat.LAT_Rg = 5E-9;      % radius of gyration of monomeric LAT 
mat.D0 = 1;             % diffusion coefficient of monomer LAT
mat.df = 1.5;           % fractal dimension
mat.N11 = 1;            % monomer collision frequency
mat.b = 1;              % exponent for collision frequency 
mat.eta_bulk = 1E-3;    % bulk viscosity
mat.eta_mem = 1E-8;     % membrane viscosity
mat.bs = 1E7;           % slip coefficient for membrane on support

Nmax = 4000;            % largest cluster to track
max_percentage_lost = 0.05; % only keep simulation results until 1% of LAT is lost

% parameter to vary:
% P     : binding probability
% df    : mass-mobility scaling 
% Nmono : monomer concentration at time t = 0
% N11   : number of collision per encounter for monomers
% b     : exponent for increase of number of collision N_ij = N11 * (i*j)^b
vary = 'P';
% values of quantity defined by vary
data_array = [1E-4, 1E-3, 1E-2, 1E-1];

% plotting options
fs = 12;
lw = 2;
set(0,'defaulttextinterpreter', 'latex');

%% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%   run simulation     %%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% number of data for varying parameter
n_data = numel(data_array);
% cell arrays to store data 
mean_csize = cell(n_data,1);
t_array = cell(n_data,1);

% loop over all parameters
for idata = 1:n_data

    if strcmp(vary, 'Nmono')
        Nmono = data_array(idata); %#ok<UNRCH>
    elseif strcmp(vary, 'P')
        mat.P = data_array(idata); %#ok<UNRCH>
    elseif strcmp(vary, 'df') 
        mat.df = data_array(idata); %#ok<UNRCH>
    elseif strcmp(vary,'N11')
        mat.N11 = data_array(idata); %#ok<UNRCH>
    elseif strcmp(vary,'b')
        mat.b = data_array(idata);
    end

    fprintf('running input %d\n', idata);

    % pre-evaluate aggregation kernel
    kij = zeros( (Nmax + 1)*Nmax/2,1 );
    for isize = 1:Nmax

        for jsize = 1:Nmax
    
            % Brownian kernelc
            kij_brownian = ES(mat, isize^(1/mat.df) * mat.LAT_Rg) + ES(mat, jsize^(1/mat.df) * mat.LAT_Rg);
    
            % number of collision per encounter
            N_ij = mat.N11 * (isize * jsize)^mat.b;
    
            % reaction part of kernel
            kij_rctn = mat.P * N_ij / ( mat.P * N_ij + (1-mat.P) );

            % complete reaction kernel 
            kij( (isize - 1)*Nmax + jsize ) = kij_brownian * kij_rctn;

        end
    
    end


    % initialize initial conditions  
    ct = zeros(Nmax, 1);
    ct(1) = Nmono;
    
    % integrate in time
    [t_array_full,ct] = ode45(@(t,ct) fkRHS_preevald(kij, ct), [0, Tsim], ct);

    % check up to where LAT is conserved and cut off timepoints accordingly
    total_LAT_t = sum( ct .* (1:Nmax), 2 );
    nt_final = find( total_LAT_t/Nmono > (1-max_percentage_lost), 1, 'last');
    t_array{idata} = t_array_full(1:nt_final);
    
    %%%%% compute mean cluster size
    mean_csize{idata} = zeros(nt_final,1);
    for it = 1:nt_final
        mean_csize{idata}(it) =  sum( ct(it,:) .* (1:Nmax) )/sum(ct(it,:)) ; 
    end

end

% save data at end of simulation
save(sprintf('Test_production_data_vary_%s', vary) );


%% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%      plotting        %%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
figure(); hold on;
for idata = 1:n_data
    plot(t_array{idata}, mean_csize{idata}, 'LineWidth',lw)
end
set(gca, 'xscale', 'log'); set(gca, 'yscale', 'log');
grid

xlabel('$t^\ast$', 'FontSize',fs)
ylabel('$s$', 'FontSize',fs);


%% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%% function definitions %%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

function fk = fkRHS_preevald(kij, ct)
% compute right-hand side of system of ODEs using a pre-computed reaction
% kernel kij
% inputs: 
% kij   : reaction kernel
% ct    : array of concentrations

    % number of concentrations 
    N = numel(ct);
    % initial right-hand side
    fk = zeros(N,1);
    
    % assemble right-hand side
    for i = 1:N 

        for j = 1:N

            if j <= i-1

                % only stored upper triangular part of reaction matrix
                row_idx = ( (i-j) > j ) * (i-j) + ( (i-j) <= j ) * j;
                col_idx = ( (i-j) > j ) * j + ( (i-j) <= j ) * (i-j);

                % component (i-j), j of kij
                kij_imj_j = kij( (row_idx - 1) * N + col_idx);
                
                % first term of right-hand side of ODE
                fk(i) = fk(i) + kij_imj_j/2 * ct(j)*ct(i-j);

            end


            % only stored upper triangular part of matrix
            % row_idx = max( [i, j]);
            row_idx = ( i > j ) * i + ( i <= j ) * j;
            % col_idx = min( [i, j]);
            col_idx = ( i > j ) * j + ( i <= j ) * i;
            
            % component i,j of kij
            kij_ij = kij( (row_idx - 1) * N + col_idx);
            
            % second term of right-hand side of ODE
            fk(i) = fk(i) - ct(i)* kij_ij * ct(j);

        end

    end

end

function Dtrans = ES(mat, R)
% determine diffusion coefficients of clusters based on Evans-Sackmann
% theory for supported lipid bilayers
% NOTE: we assume the intrinsic particle drag on the protein is equal to
% the drag coefficient between the membrane and support
% NOTE: We evaluate diffusion coefficient relative to monomer diffusion 
% coefficient to ensure that the monomar diffusivity matches the one
% measured in experiments
    
    % reduced radius 
    red_eps = R * sqrt( mat.bs / mat.eta_mem );
    
    % translational drag coefficient
    lambda_T = 4 * pi * mat.eta_mem * ( red_eps^2/4 * ( 1 + 1 ) + red_eps * besselk(1,red_eps)/besselk(0,red_eps) );

    % reduced radius of monomer
    red_eps_0 = mat.LAT_Rg * sqrt( mat.bs / mat.eta_mem );
    
    % translational drag coefficient of monomer
    lambda_T_0 = 4 * pi * mat.eta_mem * ( red_eps_0^2/4 * ( 1 + 1 ) + red_eps_0 * besselk(1,red_eps_0)/besselk(0,red_eps_0) );

    % evaluate diffusion coefficient relative to monomer diffusion coefficient
    Dtrans = mat.D0 * lambda_T_0/lambda_T; 
    

end
