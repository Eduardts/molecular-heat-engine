// Simple molecular dynamics simulator (CPU-only)
// - Lennard-Jones 2D particles
// - Velocity-Verlet integrator
// - Box size oscillates to emulate a piston (compute rough work = -P dV)
// - Simple thermostat toggles between hot and cold target temperatures on a cycle
// - Outputs CSV with time, temperature, kinetic, potential, total_energy, volume, pressure, work_accum
#include <bits/stdc++.h>
using namespace std;

struct Vec2 { double x=0, y=0; Vec2(){} Vec2(double a,double b):x(a),y(b){} Vec2& operator+=(const Vec2& o){x+=o.x;y+=o.y;return *this;} Vec2 operator+(const Vec2& o)const{return Vec2(x+o.x,y+o.y);} Vec2 operator-(const Vec2& o)const{return Vec2(x-o.x,y-o.y);} Vec2 operator*(double s)const{return Vec2(x*s,y*s);} };
double norm2(const Vec2& v){ return v.x*v.x + v.y*v.y; }

int main(int argc,char** argv){
    // Default parameters
    int N = 64;
    double density = 0.8;
    double dt = 0.005;
    int steps = 20000;
    double cutoff = 2.5;
    double hot_temp = 1.5;
    double cold_temp = 0.5;
    double cycle_period = 2000; // steps per half-cycle (hot/cold)
    double piston_amp = 0.1; // relative volume amplitude
    string out_csv = "simulation_output.csv";

    // parse simple args (key=value)
    for(int i=1;i<argc;i++){
        string s=argv[i];
        auto pos=s.find('=');
        if(pos==string::npos) continue;
        string k=s.substr(0,pos), v=s.substr(pos+1);
        if(k=="N") N=stoi(v);
        if(k=="density") density=stod(v);
        if(k=="dt") dt=stod(v);
        if(k=="steps") steps=stoi(v);
        if(k=="hot_temp") hot_temp=stod(v);
        if(k=="cold_temp") cold_temp=stod(v);
        if(k=="cycle_period") cycle_period=stoi(v);
        if(k=="piston_amp") piston_amp=stod(v);
        if(k=="out") out_csv=v;
    }

    int nx = max(2,(int)round(sqrt(N)));
    int ny = (N+nx-1)/nx;
    double L = sqrt(N/density);
    vector<Vec2> pos(N), vel(N), force(N);
    // initialize lattice positions
    int idx=0;
    for(int j=0;j<ny && idx<N;j++){
        for(int i=0;i<nx && idx<N;i++){
            pos[idx].x = (i + 0.5) * L / nx;
            pos[idx].y = (j + 0.5) * L / ny;
            idx++;
        }
    }
    // small random initial velocities
    std::mt19937_64 rng(12345);
    std::normal_distribution<double> nd(0.0,1.0);
    for(int i=0;i<N;i++){
        vel[i].x = nd(rng)*0.1;
        vel[i].y = nd(rng)*0.1;
    }

    auto apply_periodic = [&](Vec2 &r){
        if(r.x < 0) r.x += L;
        if(r.y < 0) r.y += L;
        if(r.x >= L) r.x -= L;
        if(r.y >= L) r.y -= L;
    };

    auto minimum_image = [&](Vec2 dr){
        if(dr.x >  L/2) dr.x -= L;
        if(dr.x < -L/2) dr.x += L;
        if(dr.y >  L/2) dr.y -= L;
        if(dr.y < -L/2) dr.y += L;
        return dr;
    };

    ofstream fout(out_csv);
    fout << "time,temperature,kinetic,potential,total_energy,volume,pressure,work_accum\n";

    double potential = 0.0;
    double work_accum = 0.0;
    double volume = L*L;
    // initial forces
    auto compute_forces_and_potential = [&]()->double{
        for(int i=0;i<N;i++){ force[i].x = force[i].y = 0.0; }
        double pot = 0.0;
        double cutoff2 = cutoff*cutoff;
        for(int i=0;i<N;i++){
            for(int j=i+1;j<N;j++){
                Vec2 dr = pos[i] - pos[j];
                dr = minimum_image(dr);
                double r2 = norm2(dr);
                if(r2 < cutoff2){
                    double invr2 = 1.0 / r2;
                    double invr6 = invr2*invr2*invr2;
                    double ff = 48.0*invr6*(invr6 - 0.5)*invr2;
                    force[i] += dr * ff;
                    force[j] += dr * (-ff);
                    pot += 4.0*invr6*(invr6 - 1.0);
                }
            }
        }
        return pot;
    };

    potential = compute_forces_and_potential();

    auto compute_kinetic = [&]()->double{
        double ke=0.0;
        for(int i=0;i<N;i++) ke += 0.5*(norm2(vel[i]));
        return ke;
    };

    // main loop
    for(int step=0; step<steps; step++){
        double time = step*dt;
        // thermostat: toggle hot/cold based on cycle
        int cycle_index = (step / cycle_period) % 2;
        double target_temp = (cycle_index==0) ? hot_temp : cold_temp;

        // piston: oscillate box size slowly with period 4*cycle_period
        double piston_period = 4.0 * cycle_period * dt;
        double piston_phase = 2*M_PI * time / piston_period;
        double scale = 1.0 + piston_amp * sin(piston_phase); // scale factor for L
        double L_old = L;
        L = sqrt(N/density) * scale;
        volume = L*L;

        // scale positions to new box size (simple affine scaling to emulate piston)
        double sx = L / L_old;
        double sy = sx;
        for(int i=0;i<N;i++){
            pos[i].x *= sx; pos[i].y *= sy;
            apply_periodic(pos[i]);
        }

        // velocity verlet first half
        for(int i=0;i<N;i++){
            vel[i] += force[i] * (0.5*dt);
            pos[i] += vel[i] * dt;
            apply_periodic(pos[i]);
        }

        potential = compute_forces_and_potential();

        // velocity verlet second half
        for(int i=0;i<N;i++){
            vel[i] += force[i] * (0.5*dt);
        }

        // simple Berendsen thermostat (weak coupling)
        double ke = compute_kinetic();
        double current_temp = (2.0 * ke) / (2.0 * N); // 2 DOF per particle
        double tau = 0.1; // thermostat time constant
        double lambda = sqrt(1.0 + dt/tau * (target_temp / (current_temp+1e-12) - 1.0));
        for(int i=0;i<N;i++){ vel[i].x *= lambda; vel[i].y *= lambda; }

        // rough pressure estimate via virial (2D)
        double virial = 0.0;
        for(int i=0;i<N;i++){
            // contribution r dot f for each particle
            virial += pos[i].x*force[i].x + pos[i].y*force[i].y;
        }
        double pressure = (2.0 * ke + virial) / (2.0 * volume); // idealized

        // estimate work done by piston: W = -P dV
        // dV = V_new - V_old = volume - L_old*L_old
        double dV = volume - L_old*L_old;
        double dW = -pressure * dV;
        work_accum += dW;

        double total_energy = ke + potential;

        if(step % 50 == 0){
            fout << time << "," << current_temp << "," << ke << "," << potential << "," << total_energy << "," << volume << "," << pressure << "," << work_accum << "\n";
        }
    }

    fout.close();
    cout << "Simulation complete. Output written to " << out_csv << "\n";
    return 0;
}