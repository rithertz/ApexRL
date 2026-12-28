"""Run the classical racing baseline on the default oval circuit."""

from apexrl.agents import ClassicalRacingAgent
from apexrl.core import RacingSimulator
from apexrl.track import create_oval_track
from apexrl.vehicle.vehicle_config import VehicleConfig

MAX_SIMULATION_SECONDS = 60.0


def main() -> None:
    """Run one headless lap and report baseline performance."""

    # Build the track and share one vehicle configuration.
    track = create_oval_track()
    vehicle_config = VehicleConfig()

    simulator = RacingSimulator(
        track=track,
        vehicle_config=vehicle_config,
    )

    agent = ClassicalRacingAgent(
        vehicle_config=vehicle_config,
    )

    # Start at the simulator's default starting position.
    snapshot = simulator.reset()
    initial_progress = snapshot.progress_state.total_progress

    speed_samples = []

    max_steps = int(MAX_SIMULATION_SECONDS / simulator.dt)
    lap_completed = False

    print("=" * 55)
    print("ApexRL - Classical Racing Baseline")
    print("=" * 55)
    print(f"Track:                 {track.name}")
    print(f"Track length:          {track.length:.2f} m")
    print("Target speed:          12.00 m/s")
    print(f"Physics frequency:     {1.0 / simulator.dt:.0f} Hz")
    print(f"Maximum duration:      {MAX_SIMULATION_SECONDS:.1f} s")
    print("-" * 55)

    for _ in range(max_steps):
        control = agent.compute_control(
            track,
            snapshot.vehicle_state,
        )

        snapshot = simulator.step(control)

        speed_samples.append(snapshot.vehicle_state.speed)

        progress_covered = snapshot.progress_state.total_progress - initial_progress

        if snapshot.terminated:
            break

        if progress_covered >= track.length:
            lap_completed = True
            break

    # Calculate final experiment metrics.
    progress_covered = snapshot.progress_state.total_progress - initial_progress

    average_speed = sum(speed_samples) / len(speed_samples) if speed_samples else 0.0

    maximum_speed = max(speed_samples, default=0.0)

    if lap_completed:
        result = "LAP COMPLETED"
    elif snapshot.terminated:
        result = "TERMINATED: OFF TRACK"
    else:
        result = "TIME LIMIT REACHED"

    print(f"Result:                {result}")
    print("-" * 55)
    print(f"Steps:                 {snapshot.step_count}")
    print(f"Simulation time:       {snapshot.elapsed_time:.2f} s")
    print(f"Progress covered:      {progress_covered:.2f} m")
    print(f"Lap completion:        {progress_covered / track.length * 100:.2f}%")
    print(f"Average speed:         {average_speed:.2f} m/s")
    print(f"Maximum speed:         {maximum_speed:.2f} m/s")
    print(f"Final speed:           {snapshot.vehicle_state.speed:.2f} m/s")
    print(
        f"Final position:        ({snapshot.vehicle_state.x:.2f}, {snapshot.vehicle_state.y:.2f})"
    )
    print(f"On track:              {snapshot.on_track}")
    print(f"Progress status:       {snapshot.progress_state.status}")
    print(f"Lap index:             {snapshot.progress_state.lap_index}")
    print(f"Progress direction:    {snapshot.progress_state.direction}")

    if snapshot.termination_reason is not None:
        print(f"Termination reason:    {snapshot.termination_reason}")

    if snapshot.progress_state.reason is not None:
        print(f"Progress diagnostic:   {snapshot.progress_state.reason}")

    print("=" * 55)


if __name__ == "__main__":
    main()
