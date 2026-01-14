import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import folium
from streamlit_folium import st_folium

# Page configuration
st.set_page_config(
    page_title="SSH Attack Dashboard",
    page_icon="🔒",
    layout="wide"
)

# Load data
@st.cache_data
def load_data():
    attacks = pd.read_csv('data/attacks_with_clusters.csv')
    attacks['timestamp'] = pd.to_datetime(attacks['timestamp'])
    ip_profiles = pd.read_csv('data/clustered_ips.csv')
    return attacks, ip_profiles

attacks_df, ip_profiles_df = load_data()

# ============================================================
# HEADER
# ============================================================
st.title("🔒 SSH Brute-Force Attack Dashboard")
st.markdown("**Low-Code Threat Intelligence for SMEs**")
st.markdown("---")

# ============================================================
# KEY METRICS
# ============================================================
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Total Attacks", f"{len(attacks_df):,}")
    
with col2:
    st.metric("Unique Attackers", f"{attacks_df['src_ip_hash'].nunique():,}")
    
with col3:
    st.metric("Attack Period", "8 days")
    
with col4:
    high_volume = len(ip_profiles_df[ip_profiles_df['cluster_label'] == 'High-Volume Botnet'])
    st.metric("High-Risk IPs", f"{high_volume:,}", delta="Critical")

st.markdown("---")

# ============================================================
# CLUSTER OVERVIEW
# ============================================================
st.header("📊 Attack Pattern Clusters")

col1, col2 = st.columns(2)

with col1:
    cluster_counts = ip_profiles_df['cluster_label'].value_counts()
    fig_pie = px.pie(
        values=cluster_counts.values,
        names=cluster_counts.index,
        title="Distribution of Attack Types",
        color_discrete_sequence=px.colors.qualitative.Set3
    )
    st.plotly_chart(fig_pie, use_container_width=True)

with col2:
    cluster_stats = ip_profiles_df.groupby('cluster_label').agg({
        'attempt_count': 'mean',
        'unique_usernames': 'mean',
        'unique_passwords': 'mean'
    }).reset_index()
    
    fig_bar = px.bar(
        cluster_stats,
        x='cluster_label',
        y='attempt_count',
        title="Average Attempts per Cluster Type",
        labels={'attempt_count': 'Avg Attempts', 'cluster_label': 'Cluster Type'},
        color='cluster_label',
        color_discrete_sequence=px.colors.qualitative.Set3
    )
    st.plotly_chart(fig_bar, use_container_width=True)

st.markdown("---")

# ============================================================
# TIMELINE ANALYSIS
# ============================================================
st.header("📈 Attack Timeline")

attacks_timeline = attacks_df.groupby(attacks_df['timestamp'].dt.date).size().reset_index()
attacks_timeline.columns = ['date', 'count']

fig_timeline = px.line(
    attacks_timeline,
    x='date',
    y='count',
    title="Daily Attack Volume",
    labels={'count': 'Number of Attacks', 'date': 'Date'},
    markers=True
)
fig_timeline.update_traces(line_color='#FF6B6B', line_width=3)
st.plotly_chart(fig_timeline, use_container_width=True)

st.subheader("⏰ Attack Patterns by Hour")
hourly_attacks = attacks_df.groupby('hour').size().reset_index()
hourly_attacks.columns = ['hour', 'count']

fig_hourly = px.bar(
    hourly_attacks,
    x='hour',
    y='count',
    title="Attacks by Hour of Day",
    labels={'count': 'Number of Attacks', 'hour': 'Hour (24h)'},
    color='count',
    color_continuous_scale='Reds'
)
st.plotly_chart(fig_hourly, use_container_width=True)

st.markdown("---")

# ============================================================
# GEOSPATIAL ANALYSIS
# ============================================================
st.header("🌍 Global Attack Origins")
st.caption("⚠️ Country-level aggregation only (GDPR compliant - no individual IP locations displayed)")

# Aggregate by country
country_stats = ip_profiles_df.groupby('country').agg({
    'attempt_count': 'sum',
    'src_ip_hash': 'count',
    'unique_usernames': 'mean',
    'unique_passwords': 'mean'
}).reset_index()

country_stats.columns = ['country', 'total_attempts', 'unique_ips', 'avg_usernames', 'avg_passwords']
country_stats = country_stats[country_stats['country'] != 'Unknown'].sort_values('total_attempts', ascending=False)

# Calculate percentages
total_attempts = country_stats['total_attempts'].sum()
country_stats['percentage'] = (country_stats['total_attempts'] / total_attempts * 100).round(1)

col1, col2 = st.columns([2, 1])

with col1:
    m = folium.Map(location=[20, 0], zoom_start=2, tiles='OpenStreetMap')
    
    country_coords = {
        'United States': [37.0902, -95.7129], 'Canada': [56.1304, -106.3468],
        'United Kingdom': [55.3781, -3.4360], 'Netherlands': [52.1326, 5.2913],
        'Australia': [-25.2744, 133.7751], 'Germany': [51.1657, 10.4515],
        'South Korea': [35.9078, 127.7669], 'Singapore': [1.3521, 103.8198],
        'Bulgaria': [42.7339, 25.4858], 'India': [20.5937, 78.9629],
        'Hong Kong': [22.3193, 114.1694], 'China': [35.8617, 104.1954],
        'Taiwan': [23.6978, 120.9605], 'France': [46.2276, 2.2137],
        'Indonesia': [-0.7893, 113.9213], 'Russia': [61.5240, 105.3188],
        'Brazil': [-14.2350, -51.9253], 'Japan': [36.2048, 138.2529],
        'Vietnam': [14.0583, 108.2772], 'Thailand': [15.8700, 100.9925],
        'Turkey': [38.9637, 35.2433], 'Poland': [51.9194, 19.1451],
        'Spain': [40.4637, -3.7492], 'Italy': [41.8719, 12.5674],
        'Ukraine': [48.3794, 31.1656], 'Iran': [32.4279, 53.6880],
        'Pakistan': [30.3753, 69.3451], 'Bangladesh': [23.6850, 90.3563],
        'Mexico': [23.6345, -102.5528], 'Argentina': [-38.4161, -63.6167],
        'South Africa': [-30.5595, 22.9375], 'Egypt': [26.8206, 30.8025],
        'Saudi Arabia': [23.8859, 45.0792], 'Romania': [45.9432, 24.9668],
        'Czech Republic': [49.8175, 15.4730], 'Sweden': [60.1282, 18.6435],
        'Norway': [60.4720, 8.4689], 'Finland': [61.9241, 25.7482],
        'Denmark': [56.2639, 9.5018], 'Belgium': [50.5039, 4.4699],
        'Austria': [47.5162, 14.5501], 'Switzerland': [46.8182, 8.2275],
        'Portugal': [39.3999, -8.2245], 'Greece': [39.0742, 21.8243],
        'Hungary': [47.1625, 19.5033], 'Ireland': [53.4129, -8.2439],
        'New Zealand': [-40.9006, 174.8860], 'Malaysia': [4.2105, 101.9758],
        'Philippines': [12.8797, 121.7740], 'Israel': [31.0461, 34.8516],
        'United Arab Emirates': [23.4241, 53.8478], 'Colombia': [4.5709, -74.2973],
        'Chile': [-35.6751, -71.5430], 'Peru': [-9.1900, -75.0152],
        'Latvia': [56.8796, 24.6032], 'Lithuania': [55.1694, 23.8813],
        'Estonia': [58.5953, 25.0136], 'Croatia': [45.1, 15.2],
        'Serbia': [44.0165, 21.0059], 'Slovakia': [48.669, 19.699],
        'Slovenia': [46.1512, 14.9955], 'Luxembourg': [49.8153, 6.1296],
        'Iceland': [64.9631, -19.0208], 'Malta': [35.9375, 14.3754],
        'Cyprus': [35.1264, 33.4299], 'Albania': [41.1533, 20.1683],
        'Bosnia and Herzegovina': [43.9159, 17.6791], 'Montenegro': [42.7087, 19.3744],
        'North Macedonia': [41.6086, 21.7453]
    }
    
    for _, row in country_stats.head(50).iterrows():
        if row['country'] in country_coords:
            radius = min(max(row['total_attempts'] / 500, 5), 40)
            
            if row['total_attempts'] > 10000:
                color = 'darkred'
            elif row['total_attempts'] > 5000:
                color = 'red'
            elif row['total_attempts'] > 1000:
                color = 'orange'
            else:
                color = 'lightblue'
            
            folium.CircleMarker(
                location=country_coords[row['country']],
                radius=radius,
                popup=folium.Popup(
                    f"""<b>{row['country']}</b><br>
                    Total Attempts: {row['total_attempts']:,} ({row['percentage']:.1f}%)<br>
                    Unique IPs: {row['unique_ips']:,}<br>
                    Avg Usernames: {row['avg_usernames']:.1f}<br>
                    Avg Passwords: {row['avg_passwords']:.1f}""",
                    max_width=250
                ),
                color=color,
                fill=True,
                fillColor=color,
                fillOpacity=0.7,
                weight=2
            ).add_to(m)
    
    st_folium(m, width=700, height=400)

with col2:
    st.subheader("Top 15 Countries")
    
    display_df = country_stats.head(15)[['country', 'total_attempts', 'unique_ips', 'percentage']].copy()
    display_df.columns = ['Country', 'Total Attempts', 'Unique IPs', '%']
    
    st.dataframe(display_df, use_container_width=True, hide_index=True)
    
    st.metric("Countries Detected", len(country_stats))
    if len(country_stats) > 0:
        st.metric("Top Country", f"{country_stats.iloc[0]['country']}")
        st.metric("Top Attacks", f"{country_stats.iloc[0]['total_attempts']:,}")

st.markdown("---")

# ============================================================
# CREDENTIAL ANALYSIS
# ============================================================
st.header("🔑 Most Targeted Credentials")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Top 15 Usernames")
    top_users = attacks_df['username'].value_counts().head(15)
    fig_users = px.bar(
        x=top_users.values,
        y=top_users.index,
        orientation='h',
        labels={'x': 'Attempts', 'y': 'Username'},
        color=top_users.values,
        color_continuous_scale='Blues'
    )
    fig_users.update_layout(showlegend=False)
    st.plotly_chart(fig_users, use_container_width=True)

with col2:
    st.subheader("Top 15 Passwords")
    top_passwords = attacks_df['password'].value_counts().head(15)
    fig_passwords = px.bar(
        x=top_passwords.values,
        y=top_passwords.index,
        orientation='h',
        labels={'x': 'Attempts', 'y': 'Password'},
        color=top_passwords.values,
        color_continuous_scale='Oranges'
    )
    fig_passwords.update_layout(showlegend=False)
    st.plotly_chart(fig_passwords, use_container_width=True)

st.markdown("---")

# ============================================================
# HIGH-RISK IP DETAILS
# ============================================================
st.header("⚠️ High-Risk Attackers (Botnets)")

high_risk_ips = ip_profiles_df[ip_profiles_df['cluster_label'] == 'High-Volume Botnet'].sort_values('attempt_count', ascending=False)

st.dataframe(
    high_risk_ips[['src_ip_hash', 'attempt_count', 'duration_hours', 'unique_usernames', 'unique_passwords', 'country']].head(20),
    use_container_width=True,
    hide_index=True
)

st.markdown("---")

# ============================================================
# CLUSTER FILTER
# ============================================================
st.header("🔍 Explore by Cluster Type")

selected_cluster = st.selectbox(
    "Select Attack Type:",
    options=['All'] + sorted(list(attacks_df['cluster_label'].unique()))
)

if selected_cluster != 'All':
    filtered_attacks = attacks_df[attacks_df['cluster_label'] == selected_cluster]
else:
    filtered_attacks = attacks_df

st.write(f"**{len(filtered_attacks):,} attacks** in selected category")

st.dataframe(
    filtered_attacks[['timestamp', 'src_ip_hash', 'username', 'password', 'cluster_label', 'country']].head(100),
    use_container_width=True,
    hide_index=True
)

# ============================================================
# FOOTER
# ============================================================
st.markdown("---")
st.markdown("**📊 Dashboard Statistics:**")
st.markdown(f"- Data Period: {attacks_df['timestamp'].min().date()} to {attacks_df['timestamp'].max().date()}")
st.markdown(f"- Clustering Quality (Silhouette Score): **0.850** ✅")
st.markdown(f"- Countries Identified: **{ip_profiles_df['country'].nunique():,}**")
st.markdown(f"- Last Updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")