"""Launch the interactive ApexRL racing application."""

from apexrl.agents import ClassicalRacingAgent
from apexrl.application.config import ApplicationConfig
from apexrl.application.pygame_app import PygameApplication
from apexrl.application.session import ApplicationSession
from apexrl.core import RacingSimulator
from apexrl.track import create_oval_track
from apexrl.vehicle.vehicle_config import VehicleConfig


def main() -> None:
    """Build and launch an interactive racing session."""

    track = create_oval_track()
    vehicle_config = VehicleConfig()

    simulator = RacingSimulator(
        track=track,
        vehicle_config=vehicle_config,
    )

    classical_agent = ClassicalRacingAgent(
        vehicle_config=vehicle_config,
    )

    session = ApplicationSession(
        simulator,
        classical_agent=classical_agent,
    )

    config = ApplicationConfig(
        title="ApexRL | Apex Performance Lab",
        window_width=1440,
        window_height=900,
        render_fps=60,
    )

    application = PygameApplication(
        session=session,
        config=config,
    )

    print("=" * 55)
    print("APEXRL - INTERACTIVE RACING SIMULATOR")
    print("=" * 55)
    print(f"Track: {track.name}")
    print(f"Track length: {track.length:.2f} m")
    print()
    print("CONTROLS")
    print("  W / UP       Accelerate")
    print("  S / DOWN     Brake")
    print("  A / LEFT     Steer left")
    print("  D / RIGHT    Steer right")
    print("  SPACE        Pause / Resume")
    print("  R            Reset")
    print("  TAB          Manual / Classical")
    print("  C            Overview / Follow camera")
    print("  V            Toggle sensor rays")
    print("  T            Toggle trajectory")
    print("  P            Toggle pursuit diagnostics")
    print("  MOUSE WHEEL  Zoom")
    print("  ESC          Exit")
    print("=" * 55)

    application.run()


if __name__ == "__main__":
    main()
