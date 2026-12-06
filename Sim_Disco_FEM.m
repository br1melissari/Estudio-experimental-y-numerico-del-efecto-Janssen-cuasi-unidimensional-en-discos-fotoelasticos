% SIMULACIÓN NUMÉRICA FEM: DISCO ÚNICO
clear; clc; close all;

%% 1. PARÁMETROS DEL ENSAYO Y GEOMETRÍA
R = 0.006;                   % Radio del disco (m)
t = 0.004;                   % Espesor del disco (m)

T = readtable('1disco.csv', 'VariableNamingRule', 'preserve');
t_vec     = T.("Time (s)");
force_csv = T.("Mass (kg)") * 9.81; 
force_csv = max(0, force_csv);      
fps       = round(length(t_vec)/max(t_vec));
frames    = length(t_vec);
P_exp     = force_csv;

%% 2. PROPIEDADES MECÁNICAS Y ÓPTICAS
E = 3e6; nu = 0.45;         
E_star = E / (1 - nu^2);    
C_opt = 2.9e-9; %Obtenida experimentalmente, cuantifica cantidad de franjas por Newton de fuerza             
lambda = 540e-9;            
f_sigma = lambda / C_opt;   
K_base = (pi * t) / f_sigma;

%% 3. MALLADO FEM 2D SIMÉTRICO (ALTA RESOLUCIÓN)
disp('Generando malla de elementos finitos de alta densidad...');
N_grid = 80; % Grilla densa para franjas bien definidas, se puede variar para disminuir la potencia de computo necesaria
x_lin = linspace(0, R, N_grid);
y_lin = linspace(0, R, N_grid);
[X_grid, Y_grid] = meshgrid(x_lin, y_lin);
mask = (X_grid.^2 + Y_grid.^2) <= R^2;
nodes_quad = [X_grid(mask), Y_grid(mask)];

nodes = unique([nodes_quad; -nodes_quad(:,1), nodes_quad(:,2); ...
                nodes_quad(:,1), -nodes_quad(:,2); ...
                -nodes_quad(:,1), -nodes_quad(:,2)], 'rows');
nodes = round(nodes * 1e8) / 1e8;
tri = delaunay(nodes(:,1), nodes(:,2));
num_nodes = size(nodes, 1);
num_elements = size(tri, 1);

% Identificación matemática exacta del perímetro (Borde real)
TR = triangulation(tri, nodes);
bnd_edges = freeBoundary(TR); % Aristas del contorno exterior [Nodo1, Nodo2]
boundary_nodes = unique(bnd_edges(:));

[~, top_pole_node] = max(nodes(:, 2));
[~, bot_pole_node] = min(nodes(:, 2));

%% 4. MATRIZ DE RIGIDEZ GLOBAL (K) PARA CALCULO DE DEFORMACION
disp('Ensamblando matriz de rigidez global...');
D = E_star * [1, nu, 0; nu, 1, 0; 0, 0, (1-nu)/2];
I_idx = zeros(num_elements * 36, 1);
J_idx = zeros(num_elements * 36, 1);
V = zeros(num_elements * 36, 1);
idx = 1; B_matrices = cell(num_elements, 1);

for e = 1:num_elements
    n = tri(e, :);
    x_el = nodes(n, 1); y_el = nodes(n, 2);
    A_el = 0.5 * abs(det([1 x_el(1) y_el(1); 1 x_el(2) y_el(2); 1 x_el(3) y_el(3)]));
    
    b1 = y_el(2)-y_el(3); c1 = x_el(3)-x_el(2);
    b2 = y_el(3)-y_el(1); c2 = x_el(1)-x_el(3);
    b3 = y_el(1)-y_el(2); c3 = x_el(2)-x_el(1);
    
    B = (1/(2*A_el)) * [b1 0 b2 0 b3 0; 0 c1 0 c2 0 c3; c1 b1 c2 b2 c3 b3];
    B_matrices{e} = B;
    
    K_el = t * A_el * (B' * D * B);
    dof = [2*n(1)-1, 2*n(1), 2*n(2)-1, 2*n(2), 2*n(3)-1, 2*n(3)];
    for i = 1:6
        for j = 1:6
            I_idx(idx) = dof(i); J_idx(idx) = dof(j); V(idx) = K_el(i,j);
            idx = idx + 1;
        end
    end
end
K = sparse(I_idx(1:idx-1), J_idx(1:idx-1), V(1:idx-1), 2*num_nodes, 2*num_nodes);

%% 5. PRE-CÁLCULO NUMÉRICO FUERZA VS DESPLAZAMIENTO
disp('Evaluando rigidez de contacto numérico...');
center_line_nodes = find(abs(nodes(:,1)) < 1e-6);
fixed_dofs_x = 2 * center_line_nodes - 1; 
num_test = 30;
delta_test = linspace(0, 0.05*R, num_test); 
F_test = zeros(num_test, 1);

for i = 1:num_test
    d = delta_test(i);
    top_contact = unique([top_pole_node; boundary_nodes(nodes(boundary_nodes, 2) >= R - d)]);
    bot_contact = unique([bot_pole_node; boundary_nodes(nodes(boundary_nodes, 2) <= -R + d)]);
    
    fixed_y_top = 2*top_contact; fixed_y_bot = 2*bot_contact;
    fixed_dofs = unique([fixed_dofs_x; fixed_y_top; fixed_y_bot]);
    free_dofs = setdiff(1:(2*num_nodes), fixed_dofs);
    
    U_temp = zeros(2*num_nodes, 1);
    U_temp(fixed_y_top) = (R - d) - nodes(top_contact, 2);
    U_temp(fixed_y_bot) = (-R + d) - nodes(bot_contact, 2);
    U_temp(free_dofs) = K(free_dofs, free_dofs) \ (-K(free_dofs, fixed_dofs) * U_temp(fixed_dofs));
    
    F_test(i) = abs(sum(K(fixed_y_top, :) * U_temp));
end

[F_test_unique, unique_idx] = unique(F_test, 'stable');
delta_test_unique = delta_test(unique_idx);

delta_objetivo = interp1(F_test_unique, delta_test_unique, P_exp, 'linear', 'extrap');
delta_objetivo = max(0, delta_objetivo); 

%% 6. PREPARAR FIGURA Y VIDEO
fig = figure('Name', 'Disco FEM con Borde', 'Color', 'w', 'Position', [100, 100, 600, 600]);
v = VideoWriter('Disco_Unico_Borde_FEM.avi', 'Motion JPEG AVI');
v.FrameRate = fps; v.Quality = 100; open(v);

num_niveles = 256;
mapa_verde = [zeros(num_niveles,1), linspace(0, 1, num_niveles)', zeros(num_niveles,1)];
colormap(mapa_verde);
axes_handle = axes('Parent', fig);
axis equal off; hold on;
xlim([-R*1.2, R*1.2]); ylim([-R*1.2, R*1.2]);

mesh_plot = patch('Faces', tri, 'Vertices', nodes, 'FaceColor', 'interp', 'EdgeColor', 'none', 'Parent', axes_handle);

% Objeto gráfico para el borde preciso (usando pares de nodos con separador NaN)
X_bnd = [nodes(bnd_edges(:,1), 1), nodes(bnd_edges(:,2), 1), NaN(size(bnd_edges,1),1)]';
Y_bnd = [nodes(bnd_edges(:,1), 2), nodes(bnd_edges(:,2), 2), NaN(size(bnd_edges,1),1)]';
borde_plot = plot(X_bnd(:), Y_bnd(:), 'Color', [0.85 0.85 0.85], 'LineWidth', 1.5, 'Parent', axes_handle);

disp('Ejecutando renderizado de video FEM...');

%% 7. BUCLE PRINCIPAL DE SIMULACIÓN
for k = 1:frames
    t_sim = t_vec(k);
    P_actual = P_exp(k);
    delta_actual = delta_objetivo(k);
    
    U = zeros(2*num_nodes, 1);
    
    top_contact = unique([top_pole_node; boundary_nodes(nodes(boundary_nodes, 2) >= R - delta_actual)]);
    bot_contact = unique([bot_pole_node; boundary_nodes(nodes(boundary_nodes, 2) <= -R + delta_actual)]);
    
    fixed_y_top = 2*top_contact; fixed_y_bot = 2*bot_contact;
    fixed_dofs = unique([fixed_dofs_x; fixed_y_top; fixed_y_bot]);
    free_dofs = setdiff(1:(2*num_nodes), fixed_dofs);
    
    U(fixed_y_top) = (R - delta_actual) - nodes(top_contact, 2);
    U(fixed_y_bot) = (-R + delta_actual) - nodes(bot_contact, 2);
    U(free_dofs) = K(free_dofs, free_dofs) \ (-K(free_dofs, fixed_dofs) * U(fixed_dofs));
    
    % CALCULO DE ESFUERZOS POR ELEMENTO
    sigma_el = zeros(num_elements, 3);
    for e = 1:num_elements
        n = tri(e,:);
        U_el = U([2*n(1)-1, 2*n(1), 2*n(2)-1, 2*n(2), 2*n(3)-1, 2*n(3)]);
        sigma_el(e, :) = (D * B_matrices{e} * U_el)'; 
    end
    
    % Suavizado Nodal
    sigma_node = zeros(num_nodes, 3);
    count_node = zeros(num_nodes, 1);
    for e = 1:num_elements
        n = tri(e,:);
        sigma_node(n(1), :) = sigma_node(n(1), :) + sigma_el(e, :);
        sigma_node(n(2), :) = sigma_node(n(2), :) + sigma_el(e, :);
        sigma_node(n(3), :) = sigma_node(n(3), :) + sigma_el(e, :);
        count_node(n) = count_node(n) + 1;
    end
    sigma_node = sigma_node ./ count_node;
    
    % FOTOELASTICIDAD 
    Diff_S_node = sqrt((sigma_node(:,1) - sigma_node(:,2)).^2 + 4 * sigma_node(:,3).^2);
    I_graf_node = sin(K_base .* Diff_S_node).^2;
    
    % Renderizado
    nodes_def = nodes + [U(1:2:end), U(2:2:end)];
    
    % Actualización de superficie y borde deformado
    X_bnd = [nodes_def(bnd_edges(:,1), 1), nodes_def(bnd_edges(:,2), 1), NaN(size(bnd_edges,1),1)]';
    Y_bnd = [nodes_def(bnd_edges(:,1), 2), nodes_def(bnd_edges(:,2), 2), NaN(size(bnd_edges,1),1)]';
    
    set(mesh_plot, 'Vertices', nodes_def, 'FaceVertexCData', I_graf_node);
    set(borde_plot, 'XData', X_bnd(:), 'YData', Y_bnd(:));
    caxis(axes_handle, [0 1]);
    
    title(axes_handle, sprintf('Disco Único FEM | Fuerza: %.1f N\nTiempo: %.2f s', ...
          P_actual, t_sim), 'FontSize', 11, 'FontWeight', 'bold');
    drawnow;
    
    % Captura segura de video
    frame_img = getframe(fig);
    img_resized = imresize(frame_img.cdata, [600, 600]);
    writeVideo(v, img_resized);
end

close(v);
disp('¡Video numérico guardado exitosamente como Disco_Unico_Borde_FEM.avi!');