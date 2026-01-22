# Simple launcher for the Streamlit dashboard
import subprocess
import sys
import os

def launch_dashboard(dashboard_type="basic"):
    """
    Launch the Streamlit dashboard.
    
    Args:
        dashboard_type (str): Type of dashboard to launch ("basic" or "evidently")
    """
    
    if dashboard_type == "basic":
        dashboard_file = "streamlit_dashboard.py"
        print("🚀 Launching Basic AI Monitoring Dashboard...")
    elif dashboard_type == "evidently":
        dashboard_file = "evidently_dashboard.py"
        print("🚀 Launching Enhanced Dashboard with Evidently AI...")
    else:
        print("❌ Invalid dashboard type. Choose 'basic' or 'evidently'")
        return
    
    if not os.path.exists(dashboard_file):
        print(f"❌ Dashboard file not found: {dashboard_file}")
        return
    
    try:
        print(f"📊 Starting Streamlit server...")
        print(f"🌐 Dashboard will be available at: http://localhost:8501")
        print(f"📝 Press Ctrl+C to stop the server")
        print("-" * 50)
        
        # Launch streamlit
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", dashboard_file,
            "--server.headless", "false",
            "--server.port", "8501",
            "--browser.gatherUsageStats", "false"
        ])
        
    except KeyboardInterrupt:
        print("\n🛑 Dashboard stopped by user")
    except Exception as e:
        print(f"❌ Error launching dashboard: {str(e)}")

def main():
    """Main function with user choice."""
    print("🔍 AI MONITORING DASHBOARD LAUNCHER")
    print("=" * 40)
    print("Choose dashboard type:")
    print("1. Basic Dashboard (streamlit_dashboard.py)")
    print("2. Enhanced Dashboard with Evidently AI (evidently_dashboard.py)")
    print("3. Exit")
    
    while True:
        choice = input("\nEnter your choice (1-3): ").strip()
        
        if choice == "1":
            launch_dashboard("basic")
            break
        elif choice == "2":
            launch_dashboard("evidently")
            break
        elif choice == "3":
            print("👋 Goodbye!")
            break
        else:
            print("❌ Invalid choice. Please enter 1, 2, or 3.")

if __name__ == "__main__":
    main()